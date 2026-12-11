package app

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestGeminiMultiTurnBranchesFromOldWebReply(t *testing.T) {
	resetConversationTestState(t)
	cookie := seedConversationTestLogin(t, "web-branch-test")
	var events []string
	var branchCalls int
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Cookie") != cookie {
			t.Error("branch, history and generation must use the original account")
		}
		form, err := readConversationTestForm(r)
		if err != nil {
			return nil, err
		}
		var body string
		switch rpc := r.URL.Query().Get("rpcids"); rpc {
		case "KDNZr":
			branchCalls++
			var envelope [][][]any
			if err := json.Unmarshal([]byte(form.Get("f.req")), &envelope); err != nil {
				return nil, err
			}
			var args []string
			if err := json.Unmarshal([]byte(envelope[0][0][1].(string)), &args); err != nil {
				return nil, err
			}
			if !reflect.DeepEqual(args, []string{"c_source", "r_first"}) || envelope[0][0][3] != "generic" || r.URL.Query().Get("source-path") != "/app/source" {
				t.Errorf("branch RPC did not target the exact old web reply: %v query=%s", args, r.URL.RawQuery)
			}
			events = append(events, "branch:"+strings.Join(args, "/"))
			data := make([]any, 18)
			data[0], data[1], data[17] = "c_child", "Branch", []any{"r_cloned", "c_source", "r_first", "title"}
			body = conversationTestRPC(t, rpc, []any{data})
		case "hNvQHb":
			if !strings.Contains(form.Get("f.req"), "c_child") {
				t.Error("must read the cloned reply in the newly created chat")
			}
			events = append(events, "read:c_child")
			turn := []any{[]any{"c_child", "r_cloned"}, nil, nil, []any{[]any{[]any{"rc_cloned"}}, nil, nil, "rc_cloned"}}
			body = conversationTestRPC(t, rpc, []any{[]any{turn}})
		default:
			if !strings.HasSuffix(r.URL.Path, "/StreamGenerate") {
				return nil, fmt.Errorf("unexpected endpoint: %s", r.URL.Path)
			}
			inner, err := decodeConversationTestMessage(form)
			if err != nil {
				return nil, err
			}
			prompt := inner[0].([]any)[0].(string)
			ids := inner[2].([]any)
			events = append(events, fmt.Sprintf("send:%s/%s/%s:%s", ids[0], ids[1], ids[2], prompt))
			switch prompt {
			case "original":
				body = conversationTestRawWithIDs(t, "answer one", "c_source", "r_first", "rc_first")
			case "discarded turn":
				body = conversationTestRawWithIDs(t, "answer two", "c_source", "r_second", "rc_second")
			case "new branch question":
				body = conversationTestRawWithIDs(t, "answer branch", "c_child", "r_branch", "rc_branch")
			case "follow the child":
				body = conversationTestRawWithIDs(t, "child follow-up", "c_child", "r_child", "rc_child")
			case "follow the original":
				body = conversationTestRawWithIDs(t, "original follow-up", "c_source", "r_source", "rc_source")
			default:
				body = conversationTestRaw(t, "full history replayed")
			}
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts = true, false, 1
	rtMu.Unlock()
	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	mc := Models["gemini-3.5-flash-lite"]
	run := func(history ...map[string]any) {
		t.Helper()
		if _, _, _, err := callGeminiConv(history, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
	first := []map[string]any{msg("user", "original"), msg("assistant", "answer one")}
	discarded := []map[string]any{msg("user", "discarded turn"), msg("assistant", "answer two")}
	child := []map[string]any{msg("user", "new branch question"), msg("assistant", "answer branch")}
	run(first[0])
	run(append(first, discarded[0])...)
	run(append(first, child[0])...)
	run(append(append(first, child...), msg("user", "follow the child"))...)
	run(append(append(first, discarded...), msg("user", "follow the original"))...)
	want := []string{
		"send://:original",
		"send:c_source/r_first/rc_first:discarded turn",
		"branch:c_source/r_first", "read:c_child",
		"send:c_child/r_cloned/rc_cloned:new branch question",
		"send:c_child/r_branch/rc_branch:follow the child",
		"send:c_source/r_second/rc_second:follow the original",
	}
	if branchCalls != 1 || !reflect.DeepEqual(events, want) {
		t.Errorf("expected independent append paths with no historical replay; got %q, want %q", events, want)
	}
}

func TestDecodeWebBranchChecksProvenance(t *testing.T) {
	for _, field := range []int{16, 17} {
		t.Run(fmt.Sprint(field), func(t *testing.T) {
			m := make([]any, 18)
			m[0], m[field] = "c_child", []any{"r_cloned", "c_source", "r_old", "title"}
			envelope := func() string { return conversationTestRPC(t, "KDNZr", []any{m}) }
			if cid, rid, err := decodeWebBranch(envelope(), "c_source", "r_old"); err != nil || cid != "c_child" || rid != "r_cloned" {
				t.Fatalf("valid branch: cid=%q rid=%q err=%v", cid, rid, err)
			}
			if _, _, err := decodeWebBranch(envelope(), "c_source", "r_wrong"); err == nil {
				t.Fatal("branch must not accept different source reply")
			}
			m[0] = "c_source"
			if _, _, err := decodeWebBranch(envelope(), "c_source", "r_old"); err == nil {
				t.Fatal("branch must not accept the original conversation")
			}
		})
	}
}

func readConversationTestForm(r *http.Request) (url.Values, error) {
	data, err := io.ReadAll(r.Body)
	if err != nil {
		return nil, err
	}
	return url.ParseQuery(string(data))
}

func decodeConversationTestMessage(form url.Values) ([]any, error) {
	var outer []json.RawMessage
	if err := json.Unmarshal([]byte(form.Get("f.req")), &outer); err != nil {
		return nil, err
	}
	var encoded string
	if err := json.Unmarshal(outer[1], &encoded); err != nil {
		return nil, err
	}
	var inner []any
	err := json.Unmarshal([]byte(encoded), &inner)
	return inner, err
}

func conversationTestRPC(t *testing.T, rpc string, payload any) string {
	t.Helper()
	data, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	frame, err := json.Marshal([][]any{{"wrb.fr", rpc, string(data), nil, nil, nil, "generic"}})
	if err != nil {
		t.Fatal(err)
	}
	return ")]}'\n" + fmt.Sprintf("%d\n%s\n", len(frame), frame)
}

func conversationTestRawWithIDs(t *testing.T, text, cid, rid, rcid string) string {
	t.Helper()
	raw := conversationTestRaw(t, text)
	return strings.NewReplacer("c_test", cid, "r_test", rid, "rc_test", rcid).Replace(raw)
}

func TestArchivedConversationRequiresTheOriginalEnabledAccountAndRoute(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "branch-no-longer-usable")
	req := &convState{cid: "c_source", rid: "r_first", turn: 1, isLogin: true, accountID: id, archived: true}
	calls := 0
	proxy := withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		calls++
		return nil, fmt.Errorf("must not make an upstream request: %s", r.URL.Path)
	})
	mc := Models["gemini-3.5-flash-lite"]
	if _, err := streamGenerateConv("new question", mc, req, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "原出口") {
		t.Errorf("a branch must not switch its original egress: %v", err)
	}
	if err := accountSetStatus(id, "disabled"); err != nil {
		t.Fatal(err)
	}
	req.proxyID, req.proxyURL = 99901202, proxy
	if _, err := streamGenerateConv("new question", mc, req, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "账号已停用") {
		t.Errorf("a branch must not use a disabled account from a cached snapshot: %v", err)
	}
	if calls != 0 {
		t.Fatalf("unusable anchor sent %d upstream requests", calls)
	}
}

func TestBranchedModelsOmitSlot49(t *testing.T) {
	for _, tc := range []struct {
		name  string
		model string
	}{
		{"hydrogen-branched-omits-slot49", "gemini-4-hydrogen"},
		{"neon-branched-omits-slot49", "gemini-4-neon"},
		{"carbon-branched-omits-slot49", "gemini-4-carbon"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetConversationTestState(t)
			cookie := seedConversationTestLogin(t, "slot49-"+tc.name)
			tierMu.Lock()
			tierCache[xsrfKey(cookie, 0)] = tierEntry{tier: 2, fetched: time.Now(), ttl: time.Hour}
			tierMu.Unlock()
			var gotSlot49 []any
			withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
				form, err := readConversationTestForm(r)
				if err != nil {
					return nil, err
				}
				var body string
				switch rpc := r.URL.Query().Get("rpcids"); rpc {
				case "KDNZr":
					data := make([]any, 18)
					data[0], data[1], data[17] = "c_child", "Branch", []any{"r_cloned", "c_source", "r_first", "title"}
					body = conversationTestRPC(t, rpc, []any{data})
				case "hNvQHb":
					turn := []any{[]any{"c_child", "r_cloned"}, nil, nil, []any{[]any{[]any{"rc_cloned"}}, nil, nil, "rc_cloned"}}
					body = conversationTestRPC(t, rpc, []any{[]any{turn}})
				default:
					inner, err := decodeConversationTestMessage(form)
					if err != nil {
						return nil, err
					}
					prompt := inner[0].([]any)[0].(string)
					switch prompt {
					case "turn one":
						body = conversationTestRawWithIDs(t, "reply one", "c_source", "r_first", "rc_first")
					case "turn two":
						body = conversationTestRawWithIDs(t, "reply two", "c_source", "r_second", "rc_second")
					case "branch turn":
						gotSlot49 = append(gotSlot49, inner[49])
						body = conversationTestRawWithIDs(t, "branch reply", "c_child", "r_branch", "rc_branch")
					default:
						gotSlot49 = append(gotSlot49, inner[49])
						body = conversationTestRawWithIDs(t, "branch follow-up", "c_child", "r_branch2", "rc_branch2")
					}
				}
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})
			rtMu.Lock()
			rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts, rtVal.BranchKeepTaskSession = true, false, 1, false
			rtMu.Unlock()
			msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
			mc := Models[tc.model]
			t1 := []map[string]any{msg("user", "turn one"), msg("assistant", "reply one")}
			if _, _, _, err := callGeminiConv([]map[string]any{t1[0]}, mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			if _, _, _, err := callGeminiConv(append(t1, msg("user", "turn two")), mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			branchStart := append(append([]map[string]any{}, t1...), msg("user", "branch turn"))
			if _, _, _, err := callGeminiConv(branchStart, mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			branchNext := append(append([]map[string]any{}, branchStart...), msg("assistant", "branch reply"), msg("user", "branch follow-up"))
			if _, _, _, err := callGeminiConv(branchNext, mc, nil, nil, nil, nil); err != nil {
				t.Fatal(err)
			}
			if len(gotSlot49) != 2 {
				t.Fatalf("expected 2 branched StreamGenerate calls, got %d", len(gotSlot49))
			}
			for i, v := range gotSlot49 {
				if v != nil {
					t.Fatalf("call %d expected inner[49]=nil for branched %s, got %v", i, tc.model, v)
				}
			}
		})
	}
}

func TestSessionForkAndRewindInterleaving(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "fork-interleave")
	seq := 0
	var events []string
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		form, err := readConversationTestForm(r)
		if err != nil {
			return nil, err
		}
		var body string
		switch rpc := r.URL.Query().Get("rpcids"); rpc {
		case "KDNZr":
			var env [][][]any
			if err := json.Unmarshal([]byte(form.Get("f.req")), &env); err != nil {
				return nil, err
			}
			var args []string
			if err := json.Unmarshal([]byte(env[0][0][1].(string)), &args); err != nil {
				return nil, err
			}
			seq++
			bcid := fmt.Sprintf("c_fork_%d", seq)
			brid := fmt.Sprintf("r_fork_%d_0", seq)
			events = append(events, fmt.Sprintf("branch:%s@%s->%s", args[0], args[1], bcid))
			data := make([]any, 18)
			data[0], data[1], data[17] = bcid, "Branch", []any{brid, args[0], args[1], "title"}
			body = conversationTestRPC(t, rpc, []any{data})
		case "hNvQHb":
			bcid := fmt.Sprintf("c_fork_%d", seq)
			brid := fmt.Sprintf("r_fork_%d_0", seq)
			brcid := fmt.Sprintf("rc_fork_%d_0", seq)
			turn := []any{[]any{bcid, brid}, nil, nil, []any{[]any{[]any{brcid}}, nil, nil, brcid}}
			body = conversationTestRPC(t, rpc, []any{[]any{turn}})
		default:
			inner, err := decodeConversationTestMessage(form)
			if err != nil {
				return nil, err
			}
			prompt := inner[0].([]any)[0].(string)
			ids := inner[2].([]any)
			cid := ids[0].(string)
			if cid == "" {
				cid = "c_A"
			}
			events = append(events, fmt.Sprintf("send:%s:%s", cid, prompt))
			body = conversationTestRawWithIDs(t, "ans:"+prompt, cid, "r_"+prompt, "rc_"+prompt)
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts, rtVal.BranchKeepTaskSession = true, false, 1, false
	rtMu.Unlock()
	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	mc := Models["gemini-4-neon"]
	ask := func(hist ...map[string]any) {
		t.Helper()
		if _, _, _, err := callGeminiConv(hist, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}

	// Session A: A1 -> A2
	a1 := []map[string]any{msg("user", "A1"), msg("assistant", "ans:A1")}
	a2 := append(append([]map[string]any{}, a1...), msg("user", "A2"), msg("assistant", "ans:A2"))
	ask(a1[0])
	ask(append(a1, msg("user", "A2"))...)

	// Session B forks from A1: B1 -> B2 -> rewinds to B1 -> B2_rw -> B3_rw
	b1 := append(append([]map[string]any{}, a1...), msg("user", "B1"), msg("assistant", "ans:B1"))
	b2 := append(append([]map[string]any{}, b1...), msg("user", "B2"), msg("assistant", "ans:B2"))
	ask(append(a1, msg("user", "B1"))...)
	ask(append(b1, msg("user", "B2"))...)
	b2rw := append(append([]map[string]any{}, b1...), msg("user", "B2rw"), msg("assistant", "ans:B2rw"))
	ask(append(b1, msg("user", "B2rw"))...)
	ask(append(b2rw, msg("user", "B3rw"))...)

	// Back to Session A (must still append directly to c_A), then A rewinds to A1 -> A2rw -> A3rw, then back to B (still c_fork_2)
	ask(append(a2, msg("user", "A3"))...)
	a2rw := append(append([]map[string]any{}, a1...), msg("user", "A2rw"), msg("assistant", "ans:A2rw"))
	ask(append(a1, msg("user", "A2rw"))...)
	ask(append(a2rw, msg("user", "A3rw"))...)
	ask(append(b2rw, msg("user", "B3rw"), msg("assistant", "ans:B3rw"), msg("user", "B4rw"))...)
	_ = b2

	want := []string{
		"send:c_A:A1",
		"send:c_A:A2",
		"branch:c_A@r_A1->c_fork_1",
		"send:c_fork_1:B1",
		"send:c_fork_1:B2",
		"branch:c_fork_1@r_B1->c_fork_2",
		"send:c_fork_2:B2rw",
		"send:c_fork_2:B3rw",
		"send:c_A:A3",
		"branch:c_A@r_A1->c_fork_3",
		"send:c_fork_3:A2rw",
		"send:c_fork_3:A3rw",
		"send:c_fork_2:B4rw",
	}
	if !reflect.DeepEqual(events, want) {
		t.Fatalf("fork/rewind interleaving mismatch:\n got: %q\nwant: %q", events, want)
	}
}

func TestConvSweepAutoDeletesOnlyOrphanExpiredConvs(t *testing.T) {
	resetConversationTestState(t)
	prev := scheduleConvDelete
	defer func() { scheduleConvDelete = prev }()
	var deleted []string
	scheduleConvDelete = func(st convState) {
		deleted = append(deleted, st.cid)
	}
	rtMu.Lock()
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	old := time.Now().Add(-convTTL - time.Minute)
	fresh := time.Now()
	convMu.Lock()
	convStore["expired_orphan"] = &convState{cid: "c_orphan", isLogin: true, updated: old}
	convStore["expired_anchor"] = &convState{cid: "c_shared", isLogin: true, archived: true, updated: old}
	convStore["live_head"] = &convState{cid: "c_shared", isLogin: true, updated: fresh}
	convStore["expired_anon"] = &convState{cid: "c_anon", isLogin: false, updated: old}
	convMu.Unlock()

	convSweep()
	if !reflect.DeepEqual(deleted, []string{"c_orphan"}) {
		t.Fatalf("expected only c_orphan deleted, got %v", deleted)
	}
}

func TestForkWithChangedSessionMetadataAndImagesReusesAndBranchesWithoutReplay(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "fork-metadata-images")
	seq := 0
	uploads := 0
	var events []string
	var prompts []string
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		hdr := make(http.Header)
		var body string
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			hdr.Set("X-Goog-Upload-Url", "https://push.clients6.google.com/upload/fork-img")
		case "upload, finalize":
			uploads++
			body = fmt.Sprintf("/contrib_service/ttl_1d/fork-img-%d", uploads)
		default:
			form, err := url.ParseQuery(string(data))
			if err != nil {
				return nil, err
			}
			switch rpc := r.URL.Query().Get("rpcids"); rpc {
			case "KDNZr":
				var env [][][]any
				if err := json.Unmarshal([]byte(form.Get("f.req")), &env); err != nil {
					return nil, err
				}
				var args []string
				if err := json.Unmarshal([]byte(env[0][0][1].(string)), &args); err != nil {
					return nil, err
				}
				seq++
				bcid := fmt.Sprintf("c_fork_%d", seq)
				brid := fmt.Sprintf("r_fork_%d_0", seq)
				events = append(events, fmt.Sprintf("branch:%s@%s->%s", args[0], args[1], bcid))
				row := make([]any, 18)
				row[0], row[1], row[17] = bcid, "Branch", []any{brid, args[0], args[1], "title"}
				body = conversationTestRPC(t, rpc, []any{row})
			case "hNvQHb":
				bcid := fmt.Sprintf("c_fork_%d", seq)
				brid := fmt.Sprintf("r_fork_%d_0", seq)
				brcid := fmt.Sprintf("rc_fork_%d_0", seq)
				turn := []any{[]any{bcid, brid}, nil, nil, []any{[]any{[]any{brcid}}, nil, nil, brcid}}
				body = conversationTestRPC(t, rpc, []any{[]any{turn}})
			default:
				inner, err := decodeConversationTestMessage(form)
				if err != nil {
					return nil, err
				}
				prompt := inner[0].([]any)[0].(string)
				prompts = append(prompts, prompt)
				ids := inner[2].([]any)
				cid := ids[0].(string)
				if cid == "" {
					cid = "c_A"
				}
				events = append(events, fmt.Sprintf("send:%s:turn=%v", cid, inner[17]))
				rid := fmt.Sprintf("r_%d", len(prompts))
				body = conversationTestRawWithIDs(t, fmt.Sprintf("reply_%d", len(prompts)), cid, rid, "rc_"+rid)
			}
		}
		return &http.Response{StatusCode: 200, Header: hdr, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts, rtVal.BranchKeepTaskSession = true, false, 1, false
	rtMu.Unlock()

	sysPrompt := func(convID, workdir string) map[string]any {
		return map[string]any{
			"role": "system",
			"content": fmt.Sprintf(
				"<identity>Antigravity</identity>\n<user_information>\nActive Workspaces:\n- %s\nCommand Working Directory: %s\nConversation ID: %s\nArtifact Directory Path: C:\\brain\\%s\n</user_information>",
				workdir, workdir, convID, convID,
			),
		}
	}
	imgMsg := func(text, b64, ts string) map[string]any {
		return map[string]any{
			"role": "user",
			"content": []any{
				map[string]any{"type": "text", "text": text + "\n<ADDITIONAL_METADATA>\nThe current local time is: " + ts + "\n</ADDITIONAL_METADATA>"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + b64}},
			},
		}
	}
	mc := Models["gemini-4-neon"]
	ask := func(hist []map[string]any) {
		t.Helper()
		if _, _, _, err := callGeminiConv(hist, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}

	// Session A: turn 1 (img1) -> turn 2 (img2)
	sysA := sysPrompt("conv-A-1111", `C:\repo\main`)
	u1 := imgMsg("first image", "iVBORw0KGgpB", "2026-12-10T13:15:00+08:00")
	ask([]map[string]any{sysA, u1})
	u2 := imgMsg("second image", "iVBORw0KGgpC", "2026-12-10T13:18:00+08:00")
	histA2 := []map[string]any{sysA, u1, {"role": "assistant", "content": "reply_1"}, u2}
	ask(histA2)
	histA2Full := append(histA2, map[string]any{"role": "assistant", "content": "reply_2"})

	// Session B forks from Session A's latest turn with a NEW Conversation ID / Artifact Directory / worktree
	sysB := sysPrompt("conv-B-2222", `C:\repo\worktree-B`)
	histB := append([]map[string]any{sysB}, histA2Full[1:]...)
	histB = append(histB, map[string]any{"role": "user", "content": "continue in session B"})
	ask(histB)

	// Return to Session A: must branch via KDNZr from archived turn 2, never replay full history or re-upload images
	histA3 := append(append([]map[string]any{}, histA2Full...), map[string]any{"role": "user", "content": "continue in session A"})
	ask(histA3)

	// Rewind Session A: edit turn 2 user message (even if system Conversation ID changes on rewind!)
	sysARewind := sysPrompt("conv-A-rewind-3333", `C:\repo\main`)
	histARewind := []map[string]any{
		sysARewind,
		imgMsg("first image", "iVBORw0KGgpB", "2026-12-10T13:45:00+08:00"),
		{"role": "assistant", "content": "reply_1"},
		{"role": "user", "content": "edited turn 2 after rewind"},
	}
	ask(histARewind)

	if uploads != 2 {
		t.Fatalf("expected only the original 2 image uploads (zero re-uploads on fork/rewind), got %d", uploads)
	}
	wantEvents := []string{
		"send:c_A:turn=[[0]]",
		"send:c_A:turn=[[1]]",
		"send:c_A:turn=[[2]]",
		"branch:c_A@r_2->c_fork_1",
		"send:c_fork_1:turn=[[2]]",
		"branch:c_A@r_1->c_fork_2",
		"send:c_fork_2:turn=[[1]]",
	}
	if !reflect.DeepEqual(events, wantEvents) {
		t.Fatalf("fork/rewind events mismatch:\n got: %v\nwant: %v", events, wantEvents)
	}
	if !strings.Contains(prompts[2], "[System context update]:") || !strings.Contains(prompts[2], "Conversation ID: conv-B-2222") {
		t.Fatalf("expected Session B continuation to include updated session metadata, got %q", prompts[2])
	}
	if strings.Contains(prompts[2], "first image") || strings.Contains(prompts[3], "first image") || strings.Contains(prompts[4], "first image") {
		t.Fatalf("fork/rewind must send only delta, not full history replay: %q", prompts[2:])
	}
	if strings.Contains(prompts[3], "[System context update]:") {
		t.Fatalf("returning to Session A with unchanged system prompt must not inject system update: %q", prompts[3])
	}
}

func TestBranchKeepTaskSessionStartsFreshTaskSession(t *testing.T) {
	resetConversationTestState(t)
	seedConversationTestLogin(t, "keep-task-session")
	branchRPCs := 0
	seq := 0
	var events []string
	var slot49s []any
	var prompts []string
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		form, err := readConversationTestForm(r)
		if err != nil {
			return nil, err
		}
		var body string
		switch rpc := r.URL.Query().Get("rpcids"); rpc {
		case "KDNZr":
			branchRPCs++
			row := make([]any, 18)
			row[0], row[1], row[17] = "c_kdnzr", "Branch", []any{"r_kdnzr_0", "c_task_1", "r_1", "title"}
			body = conversationTestRPC(t, rpc, []any{row})
		case "hNvQHb":
			turn := []any{[]any{"c_kdnzr", "r_kdnzr_0"}, nil, nil, []any{[]any{[]any{"rc_kdnzr_0"}}, nil, nil, "rc_kdnzr_0"}}
			body = conversationTestRPC(t, rpc, []any{[]any{turn}})
		default:
			inner, err := decodeConversationTestMessage(form)
			if err != nil {
				return nil, err
			}
			prompt := inner[0].([]any)[0].(string)
			ids := inner[2].([]any)
			cid := ids[0].(string)
			if cid == "" {
				seq++
				cid = fmt.Sprintf("c_task_%d", seq)
			}
			prompts = append(prompts, prompt)
			slot49s = append(slot49s, inner[49])
			events = append(events, fmt.Sprintf("send:%s:turn=%v", cid, inner[17]))
			rid := fmt.Sprintf("r_%d", len(prompts))
			body = conversationTestRawWithIDs(t, fmt.Sprintf("ans_%d", len(prompts)), cid, rid, "rc_"+rid)
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn, rtVal.AnonFirst, rtVal.RetryAttempts, rtVal.BranchKeepTaskSession = true, false, 1, true
	rtMu.Unlock()

	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	mc := Models["gemini-4-neon"]
	ask := func(hist ...map[string]any) {
		t.Helper()
		if _, _, _, err := callGeminiConv(hist, mc, nil, nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}

	// Turn 1 -> Turn 2 on original Task Session c_task_1
	t1 := []map[string]any{msg("user", "u1"), msg("assistant", "ans_1")}
	t2 := append(append([]map[string]any{}, t1...), msg("user", "u2"), msg("assistant", "ans_2"))
	ask(t1[0])
	ask(append(t1, msg("user", "u2"))...)

	// Rewind to Turn 1 with BranchKeepTaskSession=true: must start fresh Task Session c_task_2 (49=40), NOT KDNZr
	rw1 := append(append([]map[string]any{}, t1...), msg("user", "u2_rewound"))
	ask(rw1...)
	// Follow-up on rewound branch must continue incrementally on c_task_2 with 49=40
	rw2 := append(append([]map[string]any{}, rw1...), msg("assistant", "ans_3"), msg("user", "u3_rewound"))
	ask(rw2...)
	// Original session must still continue incrementally on c_task_1 with 49=40
	ask(append(t2, msg("user", "u3_orig"))...)

	if branchRPCs != 0 {
		t.Fatalf("BranchKeepTaskSession=true must not call KDNZr for Task Session, got %d calls", branchRPCs)
	}
	wantEvents := []string{
		"send:c_task_1:turn=[[0]]",
		"send:c_task_1:turn=[[1]]",
		"send:c_task_2:turn=[[0]]",
		"send:c_task_2:turn=[[1]]",
		"send:c_task_1:turn=[[2]]",
	}
	if !reflect.DeepEqual(events, wantEvents) {
		t.Fatalf("events mismatch:\n got: %v\nwant: %v", events, wantEvents)
	}
	for i, s49 := range slot49s {
		if s49 != float64(40) {
			t.Fatalf("call %d expected inner[49]=40 (Task Session), got %v", i, s49)
		}
	}
	if !strings.Contains(prompts[2], "u1") || !strings.Contains(prompts[2], "u2_rewound") {
		t.Fatalf("fresh Task Session branch should replay full history, got %q", prompts[2])
	}
	if prompts[3] != "u3_rewound" || prompts[4] != "u3_orig" {
		t.Fatalf("follow-ups must stay incremental, got p3=%q p4=%q", prompts[3], prompts[4])
	}
}
