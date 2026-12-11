package app

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestDetectAndRewriteAllHermesSidecarKinds(t *testing.T) {
	skillPrompt := hermesSkillReviewPrefix + "\n\n" + strings.Repeat("Skill rule line.\n", 40) +
		"\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	memoryPrompt := hermesMemoryReviewPrefix + "\n\n" + strings.Repeat("Memory/USER.md routing rule.\n", 30) +
		"\nYou can only call memory and skill management tools. Other tools will be denied at runtime — do not attempt them. Exception — these configured tools are also allowed: custom_note."
	combinedPrompt := hermesCombinedReviewPrefix + "\n\n**Memory**: USER.md & MEMORY.md\n**Skills**: " + strings.Repeat("Combined rule.\n", 40) +
		"\nYou can only call memory and skill management tools. Other tools will be denied at runtime — do not attempt them."
	btwPrompt := hermesSideQuestionPrefix + "\nRules:\n- Answer ONLY the side question.\n- " + hermesSideQuestionNoTools + "\n\nSide question: What port is it listening on?"

	cases := []struct {
		name      string
		prompt    string
		wantKind  hermesSidecarKind
		wantScope string
		wantExtra string
	}{
		{"skill", skillPrompt, sidecarSkillReview, "skill management tools", ""},
		{"memory", memoryPrompt, sidecarMemoryReview, "memory and skill management tools", "Exception — these configured tools are also allowed: custom_note."},
		{"combined", combinedPrompt, sidecarCombinedReview, "memory and skill management tools", ""},
		{"btw", btwPrompt, sidecarSideQuestion, "do NOT call any tools", ""},
	}

	hashes := ""
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kind := detectHermesSidecar([]map[string]interface{}{{"role": "user", "content": tc.prompt}})
			if kind != tc.wantKind {
				t.Fatalf("detectHermesSidecar = %q, want %q", kind, tc.wantKind)
			}
			first, nextHashes := rewriteHermesSidecarPrompt(kind, tc.prompt, hashes)
			if nextHashes == hashes {
				t.Fatalf("first %s send must record a template hash", tc.name)
			}
			hashes = nextHashes
			if !strings.HasPrefix(first, fmt.Sprintf("<hermes_sidecar kind=%q>\n", string(tc.wantKind))) ||
				!strings.HasSuffix(first, "\n</hermes_sidecar>") {
				t.Fatalf("unexpected wrapper: %q", first)
			}
			if !strings.Contains(first, tc.wantScope) {
				t.Fatalf("expected scoped rule %q in %q", tc.wantScope, first)
			}
			if tc.wantExtra != "" && !strings.Contains(first, tc.wantExtra) {
				t.Fatalf("expected extra_tools clause preserved: %q", first)
			}
			if strings.Contains(first, "Other tools will be denied at runtime") || strings.Contains(first, "do not attempt them") {
				t.Fatalf("unscoped restriction tail must be fully rewritten without leftovers: %q", first)
			}
			if tc.wantExtra != "" && !strings.Contains(first, "temporarily disabled for this pass). "+tc.wantExtra+" Once this pass finishes") {
				t.Fatalf("extra_tools clause must be embedded cleanly inside rewritten sentence: %q", first)
			}
		})
	}

	// All 4 distinct templates must coexist in hashes without evicting each other,
	// so repeating every single kind now deduplicates cleanly.
	for _, tc := range cases {
		second, after := rewriteHermesSidecarPrompt(tc.wantKind, tc.prompt, hashes)
		if after != hashes {
			t.Fatalf("repeat of %s should not mutate hash set", tc.name)
		}
		if tc.wantKind == sidecarSideQuestion {
			if !strings.Contains(second, "Side question: What port is it listening on?") {
				t.Fatalf("deduplicated /btw must preserve user question, got %q", second)
			}
		} else {
			if strings.Contains(second, "rule line.") || strings.Contains(second, "routing rule.") || strings.Contains(second, "Combined rule.") {
				t.Fatalf("repeat of %s did not deduplicate rubric: %q", tc.name, second)
			}
		}
	}

	// /refine focus must reuse the deduplicated static rubric while preserving dynamic focus verbatim.
	refinePrompt := hermesSkillReviewPrefix + "\n\n" + strings.Repeat("Skill rule line.\n", 40) +
		hermesRefineFocusSplit + "Focus specifically on PowerShell 5.1 quoting." +
		"\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	refined, _ := rewriteHermesSidecarPrompt(sidecarSkillReview, refinePrompt, hashes)
	if strings.Contains(refined, "Skill rule line.") {
		t.Fatalf("/refine with previously seen static rubric should deduplicate static rubric, got %q", refined)
	}
	if !strings.Contains(refined, "Focus specifically on PowerShell 5.1 quoting.") {
		t.Fatalf("/refine must preserve dynamic user focus verbatim, got %q", refined)
	}
}

func TestHermesInterruptedToolCallSidecarEmitsEarlyCloseAndConsumesOnce(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "hermes-early-close")
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.BranchKeepTaskSession = true, false, true
	rtMu.Unlock()

	var sentPrompts []string
	var sentCIDs []string
	var sentRIDs []string
	seq := 0
	failOncePreUpstream := true

	stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
		seq++
		sentPrompts = append(sentPrompts, prompt)
		sentCIDs = append(sentCIDs, st.cid)
		sentRIDs = append(sentRIDs, st.rid)
		if seq == 3 && failOncePreUpstream {
			failOncePreUpstream = false
			st.preUpstream = true
			return &StreamResult{}, errors.New("transient pre-upstream XSRF error")
		}
		if st.cid == "" {
			st.cid = "c_0123456789abcdef"
		}
		st.taskSession = true
		rid, rcid := fmt.Sprintf("r_%d", seq), fmt.Sprintf("rc_%d", seq)
		st.rid, st.rcid = rid, rcid
		st.turn++
		reply := fmt.Sprintf("Res%d", seq)
		if seq == 2 {
			// Sidecar emits skill_manage tool_call, then Hermes hard-interrupts before sending tool result.
			reply = "```tool_call\n{\"name\":\"skill_manage\",\"arguments\":{\"action\":\"patch\",\"name\":\"dotnet-reverse\"}}\n```"
		}
		return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
	})

	tools := conversationTestTools()
	mc := Models["gemini-4-neon"]

	// Turn 1: UserMsg1 -> Res1
	h1 := []map[string]interface{}{{"role": "user", "content": "UserMsg1"}}
	if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
		t.Fatal(err)
	}
	base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

	// Sidecar Turn 1 (memory+skill combined review): returns tool_call, then client interrupts!
	combinedPrompt := hermesCombinedReviewPrefix + "\n\n**Memory**: USER.md\n**Skills**: rules\n\n" +
		"You can only call memory and skill management tools. Other tools will be denied at runtime — do not attempt them."
	rev1 := append(append([]map[string]interface{}{}, base1...),
		map[string]interface{}{"role": "user", "content": combinedPrompt},
	)
	_, calls, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
	if err != nil || len(calls) != 1 || calls[0].Function.Name != "skill_manage" {
		t.Fatalf("sidecar rev1 failed: calls=%+v err=%v", calls, err)
	}

	// Simulate server restart right after interrupted sidecar to verify sidecar_close persists in SQLite.
	convMu.Lock()
	convStore = map[string]*convState{}
	convMu.Unlock()
	loadConversations()

	// User sends UserMsg2 right after the interrupted tool_call turn.
	// First attempt hits preUpstream error -> must preserve sidecarClose for retry!
	h2 := append(append([]map[string]interface{}{}, base1...),
		map[string]interface{}{"role": "user", "content": "UserMsg2"},
	)
	if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err == nil {
		t.Fatal("expected first UserMsg2 attempt to hit simulated preUpstream error")
	}
	// Retry succeeds on same c_main and MUST still inject the early-ended closing notice.
	if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("retry UserMsg2 failed: %v", err)
	}

	// Turn 3: ordinary UserMsg3 must NOT repeat the closing notice.
	h3 := append(append([]map[string]interface{}{}, h2...),
		map[string]interface{}{"role": "assistant", "content": "Res4"},
		map[string]interface{}{"role": "user", "content": "UserMsg3"},
	)
	if _, _, _, err := callGeminiConv(h3, mc, tools, "auto", nil, nil); err != nil {
		t.Fatalf("UserMsg3 failed: %v", err)
	}

	// sentPrompts[3] is the successful UserMsg2 retry; sentPrompts[4] is UserMsg3.
	wantNotice := `[System: The previous <hermes_sidecar kind="combined_review"> pass ended early (any pending review tool calls were already handled or stopped by the client). Normal main conversation resumes below — all standard tools are available again.]`
	if !strings.HasPrefix(sentPrompts[3], wantNotice+"\n\nUserMsg2") {
		t.Fatalf("UserMsg2 retry missing deterministic early-close notice:\ngot:  %q\nwant prefix: %q", sentPrompts[3], wantNotice)
	}
	if sentPrompts[4] != "UserMsg3" {
		t.Fatalf("UserMsg3 must not repeat sidecar closing notice, got %q", sentPrompts[4])
	}
	// All turns stayed on the same web session c_0123456789abcdef.
	if sentCIDs[3] != "c_0123456789abcdef" || sentRIDs[3] != "r_2" || sentCIDs[4] != "c_0123456789abcdef" || sentRIDs[4] != "r_4" {
		t.Fatalf("unexpected cid/rid chain: cids=%v rids=%v", sentCIDs, sentRIDs)
	}
}

func TestHermesSidecarCRLFRefineQuotingAndConfigFlipFlop(t *testing.T) {
	// 1. CRLF prompt with extra_tools must not leave bare \r mid-sentence.
	crlfPrompt := hermesMemoryReviewPrefix + "\r\n\r\nRule body.\r\n\r\n" +
		"You can only call memory and skill management tools. Other tools will be denied at runtime — do not attempt them. Exception — these configured tools are also allowed: custom_note.\r\n"
	if got := detectHermesSidecar([]map[string]interface{}{{"role": "user", "content": crlfPrompt}}); got != sidecarMemoryReview {
		t.Fatalf("CRLF memory prompt not detected, got %q", got)
	}
	rewritten, hashes := rewriteHermesSidecarPrompt(sidecarMemoryReview, crlfPrompt, "")
	if strings.Contains(rewritten, "\r Once") {
		t.Fatalf("CRLF rewrite leaked bare CR mid-sentence: %q", rewritten)
	}
	if !strings.Contains(rewritten, "Exception — these configured tools are also allowed: custom_note. Once this pass finishes") {
		t.Fatalf("CRLF extra_tools clause not cleanly embedded: %q", rewritten)
	}

	// 2. /refine focus quoting the tool-restriction line must not be rewritten or break dedup.
	baseSkill := hermesSkillReviewPrefix + "\n\n" + strings.Repeat("Rubric line.\n", 20) +
		"\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	_, hashes = rewriteHermesSidecarPrompt(sidecarSkillReview, baseSkill, hashes)
	quotedFocus := "When testing Hermes sidecars, match the line:\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them.\nKeep it exact."
	refineWithQuote := hermesSkillReviewPrefix + "\n\n" + strings.Repeat("Rubric line.\n", 20) +
		hermesRefineFocusSplit + quotedFocus +
		"\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	deduped, _ := rewriteHermesSidecarPrompt(sidecarSkillReview, refineWithQuote, hashes)
	if strings.Contains(deduped, "Rubric line.") {
		t.Fatalf("/refine quoting tool-restriction line should still deduplicate static rubric: %q", deduped)
	}
	if !strings.Contains(deduped, quotedFocus) {
		t.Fatalf("/refine focus quoting tool-restriction line was mangled: %q", deduped)
	}
	// First-time send with quoted focus must also preserve the quoted focus verbatim.
	freshRefine, _ := rewriteHermesSidecarPrompt(sidecarSkillReview, refineWithQuote, "")
	if !strings.Contains(freshRefine, quotedFocus) {
		t.Fatalf("fresh /refine rewrote user focus quote instead of only the trailer: %q", freshRefine)
	}

	// 3. Config flip-flop (no extra_tools -> extra_tools -> no extra_tools) must NOT dedup
	// the 3rd pass against the superseded 1st pass (which would reference the 2nd pass's extra_tools).
	pNoExtra := hermesSkillReviewPrefix + "\n\nStatic body.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
	pWithExtra := hermesSkillReviewPrefix + "\n\nStatic body.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them. Exception — these configured tools are also allowed: web_search."
	_, h1 := rewriteHermesSidecarPrompt(sidecarSkillReview, pNoExtra, "")
	_, h2 := rewriteHermesSidecarPrompt(sidecarSkillReview, pWithExtra, h1)
	third, _ := rewriteHermesSidecarPrompt(sidecarSkillReview, pNoExtra, h2)
	if !strings.Contains(third, "Static body.") {
		t.Fatalf("reverted extra_tools config must resend full template instead of referencing superseded pass: %q", third)
	}
}

func TestOrphanedMultiTurnSidecarNeverHijacksMainSession(t *testing.T) {
	runScenario := func(t *testing.T, simulateRestart bool) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "orphan-sidecar")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst, rtVal.BranchKeepTaskSession = true, false, true
		rtMu.Unlock()

		var sentCIDs []string
		var sentPrompts []string
		seq := 0
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			seq++
			sentCIDs = append(sentCIDs, st.cid)
			sentPrompts = append(sentPrompts, prompt)
			if st.cid == "" {
				st.cid = fmt.Sprintf("c_0123456789abcd%02d", seq)
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", seq), fmt.Sprintf("rc_%d", seq)
			st.rid, st.rcid = rid, rcid
			st.turn++
			reply := fmt.Sprintf("Res%d", seq)
			if seq == 2 {
				reply = "```tool_call\n{\"name\":\"skill_view\",\"arguments\":{\"name\":\"go\"}}\n```"
			}
			return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]
		h1 := []map[string]interface{}{{"role": "user", "content": "UserMsg1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

		skillPrompt := hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": skillPrompt},
		)
		_, calls, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
		if err != nil || len(calls) != 1 {
			t.Fatalf("rev1 failed: calls=%+v err=%v", calls, err)
		}

		if simulateRestart {
			convMu.Lock()
			convStore = map[string]*convState{}
			convMu.Unlock()
			loadConversations()
		} else {
			// Interleaved /btw advances base1 from r_2 to r_3, making K_rev1 stale.
			btwPrompt := hermesSideQuestionPrefix + "\n- " + hermesSideQuestionNoTools + "\n\nSide question: Quick check?"
			btw := append(append([]map[string]interface{}{}, base1...),
				map[string]interface{}{"role": "user", "content": btwPrompt},
			)
			if _, _, _, err := callGeminiConv(btw, mc, tools, "auto", nil, nil); err != nil {
				t.Fatalf("interleaved /btw failed: %v", err)
			}
		}

		// Now stale/orphaned rev2 arrives: must NOT hijack c_main (base1)!
		rev2 := append(append([]map[string]interface{}{}, rev1...),
			map[string]interface{}{"role": "assistant", "content": "", "tool_calls": conversationCallMaps(calls)},
			map[string]interface{}{"role": "tool", "name": "skill_view", "tool_call_id": calls[0].ID, "content": "skill body"},
		)
		if _, _, _, err := callGeminiConv(rev2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("rev2 failed: %v", err)
		}

		// UserMsg2 MUST still hit c_main cleanly!
		h2 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": "UserMsg2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("UserMsg2 failed: %v", err)
		}

		rev2Idx := len(sentCIDs) - 2
		user2Idx := len(sentCIDs) - 1
		if sentCIDs[rev2Idx] != "" {
			t.Fatalf("orphaned/stale rev2 hijacked cid=%q instead of running isolated fresh session (all cids=%v)", sentCIDs[rev2Idx], sentCIDs)
		}
		if sentCIDs[user2Idx] != "c_0123456789abcd01" {
			t.Fatalf("UserMsg2 lost c_main continuity: got cid=%q (all cids=%v)", sentCIDs[user2Idx], sentCIDs)
		}
		if !strings.Contains(sentPrompts[user2Idx], "Normal main conversation resumes below") {
			t.Fatalf("UserMsg2 lost sidecar closing notice: %q", sentPrompts[user2Idx])
		}
	}

	t.Run("interleaved_btw_invalidates_rev1", func(t *testing.T) { runScenario(t, false) })
	t.Run("restart_drops_transient_rev1", func(t *testing.T) { runScenario(t, true) })
}

func TestSidecarTimeoutNeverSupersedesLiveSidecarAndStaleRev2DoesNotBlock(t *testing.T) {
	t.Run("concurrent_btw_timeout_preserves_c_main_for_user", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "btw-no-supersede")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst, rtVal.BranchKeepTaskSession = true, false, true
		rtMu.Unlock()
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 80 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		var mu sync.Mutex
		var seq int
		var sentCIDs []string
		revStarted := make(chan struct{})
		revRelease := make(chan struct{})

		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			mu.Lock()
			seq++
			n := seq
			cidIn := st.cid
			mu.Unlock()

			if strings.HasPrefix(prompt, `<hermes_sidecar kind="skill_review">`) {
				close(revStarted)
				<-revRelease
			}
			mu.Lock()
			if st.cid == "" {
				st.cid = fmt.Sprintf("c_0123456789conc%02d", n)
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			sentCIDs = append(sentCIDs, fmt.Sprintf("%d:%s", n, cidIn))
			mu.Unlock()
			return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("Res%d", n), st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]
		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

		skillPrompt := hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": skillPrompt},
		)
		revDone := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
			revDone <- err
		}()
		<-revStarted

		// Concurrent /btw times out waiting on rev1 (80ms) -> must run fresh WITHOUT superseding rev1.
		btwPrompt := hermesSideQuestionPrefix + "\n- " + hermesSideQuestionNoTools + "\n\nSide question: Status?"
		btw := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": btwPrompt},
		)
		if _, _, _, err := callGeminiConv(btw, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("/btw failed: %v", err)
		}

		// Now let rev1 complete; it must still update base1 cleanly so UserMsg2 reuses c_main.
		close(revRelease)
		if err := <-revDone; err != nil {
			t.Fatalf("rev1 failed: %v", err)
		}

		h2 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": "UserMsg2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("UserMsg2 failed: %v", err)
		}

		mu.Lock()
		got := append([]string(nil), sentCIDs...)
		mu.Unlock()
		last := got[len(got)-1]
		if !strings.HasSuffix(last, ":c_0123456789conc01") {
			t.Fatalf("UserMsg2 lost c_main after concurrent /btw timeout: calls=%v", got)
		}
	})

	t.Run("stale_turn1_rev2_does_not_block_or_supersede_turn2_btw", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "stale-rev2-t2")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst, rtVal.BranchKeepTaskSession = true, false, true
		rtMu.Unlock()
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 400 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		var mu sync.Mutex
		var seq int
		var user3CID string
		btwStarted := make(chan struct{})
		btwRelease := make(chan struct{})

		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			mu.Lock()
			seq++
			n := seq
			cidIn := st.cid
			mu.Unlock()

			if strings.HasPrefix(prompt, `<hermes_sidecar kind="side_question">`) {
				close(btwStarted)
				<-btwRelease
			}
			if strings.Contains(prompt, "UserMsg3") {
				mu.Lock()
				user3CID = cidIn
				mu.Unlock()
			}
			mu.Lock()
			if st.cid == "" {
				st.cid = fmt.Sprintf("c_0123456789t1t2%02d", n)
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			reply := fmt.Sprintf("Res%d", n)
			if n == 2 {
				reply = "```tool_call\n{\"name\":\"skill_view\",\"arguments\":{\"name\":\"go\"}}\n```"
			}
			mu.Unlock()
			return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]

		// Turn 1 + rev1 (leaves K_rev1 pointing at base1)
		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})
		skillPrompt := hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": skillPrompt},
		)
		_, calls, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil)
		if err != nil || len(calls) != 1 {
			t.Fatalf("rev1 failed: calls=%+v err=%v", calls, err)
		}

		// Turn 2 advances c_main to base2 and archives base1 (K_rev1 is now stale!)
		h2 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": "U2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base2 := append(h2, map[string]interface{}{"role": "assistant", "content": "Res3"})

		// Turn 2 /btw starts in-flight on c_main (base2)
		btwPrompt := hermesSideQuestionPrefix + "\n- " + hermesSideQuestionNoTools + "\n\nSide question: Turn 2 check?"
		btw := append(append([]map[string]interface{}{}, base2...),
			map[string]interface{}{"role": "user", "content": btwPrompt},
		)
		btwDone := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(btw, mc, tools, "auto", nil, nil)
			btwDone <- err
		}()
		<-btwStarted

		// Stale Turn-1 rev2 arrives while Turn-2 /btw is in-flight: must NOT block for 400ms
		// and must NOT supersede Turn-2 /btw!
		rev2 := append(append([]map[string]interface{}{}, rev1...),
			map[string]interface{}{"role": "assistant", "content": "", "tool_calls": conversationCallMaps(calls)},
			map[string]interface{}{"role": "tool", "name": "skill_view", "tool_call_id": calls[0].ID, "content": "body"},
		)
		t0 := time.Now()
		if _, _, _, err := callGeminiConv(rev2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("stale rev2 failed: %v", err)
		}
		if elapsed := time.Since(t0); elapsed >= 200*time.Millisecond {
			t.Fatalf("stale Turn-1 rev2 blocked %v on unrelated Turn-2 /btw flight", elapsed)
		}

		close(btwRelease)
		if err := <-btwDone; err != nil {
			t.Fatalf("Turn-2 /btw failed: %v", err)
		}

		// Turn 3 UserMsg3 MUST still hit c_main cleanly!
		h3 := append(append([]map[string]interface{}{}, base2...),
			map[string]interface{}{"role": "user", "content": "UserMsg3"},
		)
		if _, _, _, err := callGeminiConv(h3, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("UserMsg3 failed: %v", err)
		}
		if user3CID != "c_0123456789t1t201" {
			t.Fatalf("UserMsg3 lost c_main: got cid=%q, want c_0123456789t1t201", user3CID)
		}
	})
}

func TestSidecarDetachesOnClientCancelPreservingMainSessionCache(t *testing.T) {
	t.Run("client_cancel_mid_stream_finishes_in_bg_and_user_reuses_c_main", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "detach-reuse")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst, rtVal.BranchKeepTaskSession = true, false, true
		rtMu.Unlock()
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 2 * time.Second
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		var mu sync.Mutex
		var seq int
		var user2CID, user2RID, user2Prompt string
		var deltasAfterCancel atomic.Int32
		var clientCancelled atomic.Bool
		revInUpstream := make(chan struct{})
		releaseRevUpstream := make(chan struct{})

		oldRun := runConversationTurn
		runConversationTurn = func(prompt string, mc ModelConfig, st *convState, _ []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			mu.Lock()
			seq++
			n := seq
			cidIn, ridIn := st.cid, st.rid
			mu.Unlock()

			if strings.HasPrefix(prompt, `<hermes_sidecar kind="skill_review">`) {
				// Detached context must NOT be cancelled when Hermes cancels rev1's HTTP ctx.
				close(revInUpstream)
				<-releaseRevUpstream
				if st.reqCtx != nil && st.reqCtx.Err() != nil {
					return &StreamResult{}, st.reqCtx.Err()
				}
				if onDelta != nil {
					onDelta("late-delta-must-be-suppressed")
				}
				if onReasoning != nil {
					onReasoning("late-reasoning-must-be-suppressed")
				}
			}
			if strings.Contains(prompt, "UserMsg2") {
				mu.Lock()
				user2CID, user2RID, user2Prompt = cidIn, ridIn, prompt
				mu.Unlock()
			}
			mu.Lock()
			if st.cid == "" {
				st.cid = "c_0123456789det001"
			}
			st.taskSession = true
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			reply := fmt.Sprintf("Res%d", n)
			if n == 2 {
				reply = "```tool_call\n{\"name\":\"skill_view\",\"arguments\":{\"name\":\"go\"}}\n```"
			}
			mu.Unlock()
			return &StreamResult{Raw: conversationTestRawWithIDs(t, reply, st.cid, rid, rcid)}, nil
		}
		t.Cleanup(func() { runConversationTurn = oldRun })

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]

		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

		// Hermes starts background skill review with cancellable ctx.
		revCtx, revCancel := context.WithCancel(context.Background())
		skillPrompt := hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": skillPrompt},
		)
		revErrCh := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(rev1, mc, tools, "auto",
				func(string) {
					if clientCancelled.Load() {
						deltasAfterCancel.Add(1)
					}
				},
				func(string) {
					if clientCancelled.Load() {
						deltasAfterCancel.Add(1)
					}
				},
				conversationOptions{ctx: revCtx},
			)
			revErrCh <- err
		}()
		<-revInUpstream

		// Simulate Hermes immediately cancelling rev1 because user sent UserMsg2.
		tCancel := time.Now()
		revCancel()
		err := <-revErrCh
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected immediate context.Canceled returned to Hermes, got %v", err)
		}
		clientCancelled.Store(true)
		if elapsed := time.Since(tCancel); elapsed >= 200*time.Millisecond {
			t.Fatalf("cancelled sidecar took too long to return to client: %v", elapsed)
		}

		// UserMsg2 arrives right after Hermes cancels rev1; release upstream after 120ms.
		userDone := make(chan error, 1)
		go func() {
			h2 := append(append([]map[string]interface{}{}, base1...),
				map[string]interface{}{"role": "user", "content": "UserMsg2"},
			)
			_, _, _, uerr := callGeminiConv(h2, mc, tools, "auto", nil, nil)
			userDone <- uerr
		}()
		time.Sleep(120 * time.Millisecond)
		close(releaseRevUpstream)

		if uerr := <-userDone; uerr != nil {
			t.Fatalf("UserMsg2 failed: %v", uerr)
		}
		if got := deltasAfterCancel.Load(); got != 0 {
			t.Fatalf("client callbacks must never be invoked after cancel return, got %d calls", got)
		}
		if user2CID != "c_0123456789det001" || user2RID != "r_2" {
			t.Fatalf("UserMsg2 should seamlessly reuse c_main at r_2 without cold start, got cid=%q rid=%q", user2CID, user2RID)
		}
		if !strings.Contains(user2Prompt, "ended early (any pending review tool calls were already handled or stopped by the client)") {
			t.Fatalf("UserMsg2 missing deterministic early-close notice: %q", user2Prompt)
		}
		// No dead transient review keys left in convStore.
		convMu.Lock()
		for k, st := range convStore {
			if st.sidecarBaseKey != "" {
				t.Fatalf("detached sidecar must not store transient rev key %s", k)
			}
		}
		convMu.Unlock()
	})

	t.Run("already_cancelled_ctx_before_upstream_restores_base_without_calling_upstream", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "detach-precancel")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst = true, false
		rtMu.Unlock()

		var upstreamCalls atomic.Int32
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			n := upstreamCalls.Add(1)
			if st.cid == "" {
				st.cid = "c_0123456789det002"
			}
			rid, rcid := fmt.Sprintf("r_%d", n), fmt.Sprintf("rc_%d", n)
			st.rid, st.rcid = rid, rcid
			st.turn++
			return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("Res%d", n), st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]
		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."},
		)
		if _, _, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil, conversationOptions{ctx: ctx}); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
		if upstreamCalls.Load() != 1 {
			t.Fatalf("already-cancelled sidecar must not call upstream, got %d calls", upstreamCalls.Load())
		}
		// Base key must remain intact for UserMsg2.
		h2 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": "U2"},
		)
		if _, _, _, err := callGeminiConv(h2, mc, tools, "auto", nil, nil); err != nil {
			t.Fatalf("UserMsg2 failed after pre-cancelled sidecar: %v", err)
		}
	})

	t.Run("panic_in_detached_sidecar_recovers_and_releases_flight", func(t *testing.T) {
		resetConversationTestState(t)
		seedConversationTestLogin(t, "detach-panic")
		rtMu.Lock()
		rtVal.MultiTurn, rtVal.AnonFirst = true, false
		rtMu.Unlock()

		revStarted := make(chan struct{})
		releasePanic := make(chan struct{})
		seq := 0
		stubConversationTestTurn(t, func(prompt string, _ ModelConfig, st *convState) (*StreamResult, error) {
			seq++
			if strings.HasPrefix(prompt, `<hermes_sidecar kind="skill_review">`) {
				close(revStarted)
				<-releasePanic
				panic("simulated fhttp panic in detached sidecar")
			}
			if st.cid == "" {
				st.cid = "c_0123456789pan001"
			}
			rid, rcid := fmt.Sprintf("r_%d", seq), fmt.Sprintf("rc_%d", seq)
			st.rid, st.rcid = rid, rcid
			st.turn++
			return &StreamResult{Raw: conversationTestRawWithIDs(t, fmt.Sprintf("Res%d", seq), st.cid, rid, rcid)}, nil
		})

		tools := conversationTestTools()
		mc := Models["gemini-4-neon"]
		h1 := []map[string]interface{}{{"role": "user", "content": "U1"}}
		if _, _, _, err := callGeminiConv(h1, mc, tools, "auto", nil, nil); err != nil {
			t.Fatal(err)
		}
		base1 := append(h1, map[string]interface{}{"role": "assistant", "content": "Res1"})

		ctx, cancel := context.WithCancel(context.Background())
		rev1 := append(append([]map[string]interface{}{}, base1...),
			map[string]interface{}{"role": "user", "content": hermesSkillReviewPrefix + "\n\nRubric.\n\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."},
		)
		revErrCh := make(chan error, 1)
		go func() {
			_, _, _, err := callGeminiConv(rev1, mc, tools, "auto", nil, nil, conversationOptions{ctx: ctx})
			revErrCh <- err
		}()
		<-revStarted
		cancel()
		if err := <-revErrCh; !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
		// Trigger panic in detached goroutine; must recover cleanly and drain convInFlight.
		close(releasePanic)
		deadline := time.Now().Add(time.Second)
		for time.Now().Before(deadline) {
			convMu.Lock()
			n := len(convInFlight)
			convMu.Unlock()
			if n == 0 {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Fatal("detached sidecar panic did not release convInFlight")
	})

	t.Run("superseded_detached_flight_does_not_stall_retry_or_hijack_deeper_flight", func(t *testing.T) {
		resetConversationTestState(t)
		oldWait := sidecarFlightWaitTimeout
		sidecarFlightWaitTimeout = 200 * time.Millisecond
		t.Cleanup(func() { sidecarFlightWaitTimeout = oldWait })

		// Seed already-superseded detached flight on base1 (with cancelled ctx) AND a live
		// deeper flight on base2 that finishes in 30ms.
		cancelledCtx, c := context.WithCancel(context.Background())
		c()
		f1 := &convFlight{cid: "c_old", ctx: cancelledCtx, done: make(chan struct{}), isSidecar: true, superseded: true}
		f2 := &convFlight{cid: "c_new", ctx: context.Background(), done: make(chan struct{}), isSidecar: false}
		convMu.Lock()
		convInFlight["base1"] = f1
		convInFlight["base2"] = f2
		convMu.Unlock()

		go func() {
			time.Sleep(30 * time.Millisecond)
			convMu.Lock()
			delete(convInFlight, "base2")
			convMu.Unlock()
			close(f2.done)
		}()

		t0 := time.Now()
		_, _, _, rel := convTakeForCallWithSidecar([]string{"base1", "base2", "user3"}, context.Background(), nil, nil)
		rel()
		if elapsed := time.Since(t0); elapsed >= 150*time.Millisecond {
			t.Fatalf("superseded shallower flight hijacked deeper flight or stalled retry: waited %v", elapsed)
		}
	})
}
