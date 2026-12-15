package app

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestChatSessionBranchOnModelAndThinkingSwitchAndSwitchBack 覆盖用户 Q4 完整真实场景：
//  1. Chat 模式下用 4 Neon Medium 对话 2 轮（C1，不带 inner[49]=40）；
//  2. 第 3 轮切到 4 Neon High：冻结 C1@turn2 为不可变锚点，走 KDNZr 分支出 C2 并以 High 参数续接（仅发增量）；
//  3. 第 4 轮继续 4 Neon High：直接命中 C2 续接（不额外触发 KDNZr）；
//  4. 第 5 轮切换模型到 4 Hydrogen Low(off)：冻结 C2@turn4，从 C2 走 KDNZr 分支出 C3 并以 Hydrogen/Low 参数续接；
//  5. 第 6 轮切回原模型/原思考档位 4 Neon Medium（带完整历史 [u1..a5, u6]）：命中当前最长前缀 C3@turn5，
//     从 C3 走 KDNZr 分支出 C4 并以 Neon/Medium 参数续接（绝不回跳丢弃中间轮次）；
//  6. 第 7 轮 rewind 回第 2 轮历史 [u1..a2, u_rw] 并用原 4 Neon Medium：命中冻结锚点 C1@turn2，
//     再从 C1 走 KDNZr 分支出 C5，且 C1@turn2 仍留在库中可供后续再次 rewind。
func TestChatSessionBranchOnModelAndThinkingSwitchAndSwitchBack(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "chat-branch-switch")
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "chat-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	type sendRec struct {
		cid     string
		prompt  string
		mode    float64
		think   float64
		slot49  any
		hdrMode float64
		hdrThk  float64
		hdrHex  string
	}
	var mu sync.Mutex
	var sends []sendRec
	var branches []string // "srcCID->newCID"
	branchSeq := 0
	sendSeq := 0

	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		rawBody, _ := io.ReadAll(r.Body)
		vals, _ := url.ParseQuery(string(rawBody))
		var respBody string

		switch {
		case r.URL.Query().Get("rpcids") == branchConversationRPC:
			var outer [][][]any
			_ = json.Unmarshal([]byte(vals.Get("f.req")), &outer)
			var args []string
			_ = json.Unmarshal([]byte(outer[0][0][1].(string)), &args)
			srcCID, srcRID := args[0], args[1]
			mu.Lock()
			branchSeq++
			newCID := fmt.Sprintf("c_branch_%d", branchSeq)
			newRID := fmt.Sprintf("r_branch_%d", branchSeq)
			branches = append(branches, srcCID+"->"+newCID)
			mu.Unlock()
			meta := make([]any, 18)
			meta[0] = newCID
			meta[16] = []any{newRID, srcCID, srcRID}
			respBody = conversationTestRPC(t, branchConversationRPC, []any{meta})

		case r.URL.Query().Get("rpcids") == "hNvQHb":
			var outer [][][]any
			_ = json.Unmarshal([]byte(vals.Get("f.req")), &outer)
			var args []any
			_ = json.Unmarshal([]byte(outer[0][0][1].(string)), &args)
			cid := args[0].(string)
			mu.Lock()
			idx := branchSeq
			mu.Unlock()
			rid := fmt.Sprintf("r_branch_%d", idx)
			rcid := fmt.Sprintf("rc_branch_%d", idx)
			row := []any{[]any{cid, rid}, nil, nil, []any{[]any{[]any{rcid}}, nil, nil, rcid}}
			respBody = conversationTestRPC(t, "hNvQHb", []any{[]any{row}})

		default:
			var outer []any
			_ = json.Unmarshal([]byte(vals.Get("f.req")), &outer)
			var inner []any
			_ = json.Unmarshal([]byte(outer[1].(string)), &inner)
			var hdr []any
			_ = json.Unmarshal([]byte(r.Header.Get("x-goog-ext-525001261-jspb")), &hdr)

			prompt := inner[0].([]any)[0].(string)
			ids := inner[2].([]any)
			cid := ids[0].(string)
			mu.Lock()
			sendSeq++
			n := sendSeq
			if cid == "" {
				cid = "c_root_1"
			}
			sends = append(sends, sendRec{
				cid:     cid,
				prompt:  prompt,
				mode:    inner[79].(float64),
				think:   inner[80].(float64),
				slot49:  inner[49],
				hdrHex:  hdr[4].(string),
				hdrMode: hdr[14].(float64),
				hdrThk:  hdr[15].(float64),
			})
			mu.Unlock()
			rid := fmt.Sprintf("r_%d", n)
			respBody = conversationTestRawWithIDs(t, fmt.Sprintf("ans_%d", n), cid, rid, "rc_"+rid)
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(respBody)), Request: r}, nil
	})

	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	neonMed := Models["gemini-4-neon"]
	setThinkingWire(&neonMed, thinkingMedium)
	neonHigh := Models["gemini-4-neon"]
	setThinkingWire(&neonHigh, thinkingExtended)
	hydroLow := Models["gemini-4-hydrogen"]
	setThinkingWire(&hydroLow, thinkingNormal)

	ask := func(mc ModelConfig, hist []map[string]any) string {
		t.Helper()
		txt, _, _, err := callGeminiConv(hist, mc, nil, nil, nil, nil)
		if err != nil {
			t.Fatalf("callGeminiConv failed: %v", err)
		}
		return txt
	}

	// Turn 1 & Turn 2: 4 Neon Medium -> C1 (c_root_1)
	h := []map[string]any{msg("user", "u1")}
	a1 := ask(neonMed, h)
	h = append(h, msg("assistant", a1), msg("user", "u2"))
	a2 := ask(neonMed, h)
	hAfterT2 := append(append([]map[string]any{}, h...), msg("assistant", a2))

	// Turn 3: 切换思考档位到 4 Neon High -> 必须从 c_root_1 KDNZr branch 出 c_branch_1
	h = append(append([]map[string]any{}, hAfterT2...), msg("user", "u3_high"))
	a3 := ask(neonHigh, h)

	// Turn 4: 继续 4 Neon High -> 必须直接命中 c_branch_1，不再触发 KDNZr
	h = append(h, msg("assistant", a3), msg("user", "u4_high"))
	a4 := ask(neonHigh, h)

	// Turn 5: 切换模型到 4 Hydrogen Low -> 从 c_branch_1 KDNZr branch 出 c_branch_2
	h = append(h, msg("assistant", a4), msg("user", "u5_hydro"))
	a5 := ask(hydroLow, h)

	// Turn 6: 切回原模型/档位 4 Neon Medium -> 命中当前最长前缀 c_branch_2，branch 出 c_branch_3
	h = append(h, msg("assistant", a5), msg("user", "u6_back_neon_med"))
	_ = ask(neonMed, h)

	// Turn 7: rewind 回 Turn 2 历史并用原 4 Neon Medium -> 命中冻结锚点 c_root_1，branch 出 c_branch_4
	hRewind := append(append([]map[string]any{}, hAfterT2...), msg("user", "u7_rewind_t2"))
	_ = ask(neonMed, hRewind)

	wantBranches := []string{
		"c_root_1->c_branch_1",
		"c_branch_1->c_branch_2",
		"c_branch_2->c_branch_3",
		"c_root_1->c_branch_4",
	}
	if strings.Join(branches, ",") != strings.Join(wantBranches, ",") {
		t.Fatalf("unexpected branch sequence:\n got: %v\nwant: %v", branches, wantBranches)
	}
	if len(sends) != 7 {
		t.Fatalf("expected 7 sends, got %d", len(sends))
	}
	type wantSend struct {
		cid, prompt string
		mode, think float64
		hex         string
	}
	wants := []wantSend{
		{"c_root_1", "u1", 3, 4, hexNeon4},
		{"c_root_1", "u2", 3, 4, hexNeon4},
		{"c_branch_1", "u3_high", 3, 2, hexNeon4},
		{"c_branch_1", "u4_high", 3, 2, hexNeon4},
		{"c_branch_2", "u5_hydro", 1, 1, hexHydrogen4},
		{"c_branch_3", "u6_back_neon_med", 3, 4, hexNeon4},
		{"c_branch_4", "u7_rewind_t2", 3, 4, hexNeon4},
	}
	for i, w := range wants {
		got := sends[i]
		if got.slot49 != nil {
			t.Errorf("turn %d: Chat mode must keep inner[49]=nil, got %v", i+1, got.slot49)
		}
		if got.cid != w.cid || got.mode != w.mode || got.think != w.think ||
			got.hdrMode != w.mode || got.hdrThk != w.think || got.hdrHex != w.hex {
			t.Errorf("turn %d mismatch:\n got: %+v\nwant: %+v", i+1, got, w)
		}
		// 续接与分支都只能发当轮增量，绝不能重放 u1
		if i > 0 && strings.Contains(got.prompt, "u1") {
			t.Errorf("turn %d replayed old history instead of sending delta: %q", i+1, got.prompt)
		}
		if !strings.Contains(got.prompt, w.prompt) {
			t.Errorf("turn %d missing delta %q in prompt %q", i+1, w.prompt, got.prompt)
		}
	}
}

func TestProtocolThinkingTiersOpenAIAnthropicGemini(t *testing.T) {
	// 1. 不再暴露 -thinking / -thinking-medium 旧模型名
	withPoolCookie(t)
	for _, old := range []string{"gemini-4-neon-thinking", "gemini-4-hydrogen-thinking", "gemini-4-argon-thinking-medium"} {
		if _, _, err := resolveModel(old); err == nil {
			t.Errorf("removed model %q must not resolve", old)
		}
	}

	// 2. OpenAI /v1/chat/completions
	mc := Models["gemini-4-neon"]
	applyOpenAIThinkingOption(&mc, map[string]interface{}{})
	if mc.thinkWire() != thinkingMedium {
		t.Fatalf("OpenAI default thinking = %d, want %d (medium)", mc.thinkWire(), thinkingMedium)
	}
	for _, tc := range []struct {
		req  map[string]interface{}
		want int
	}{
		{map[string]interface{}{"reasoning_effort": "none"}, thinkingNormal},
		{map[string]interface{}{"reasoning_effort": "low"}, thinkingNormal},
		{map[string]interface{}{"reasoning_effort": "medium"}, thinkingMedium},
		{map[string]interface{}{"reasoning_effort": "high"}, thinkingExtended},
		{map[string]interface{}{"reasoning_effort": "xhigh"}, thinkingExtended},
		{map[string]interface{}{"reasoning": map[string]interface{}{"effort": "high"}}, thinkingExtended},
	} {
		m := Models["gemini-4-neon"]
		applyOpenAIThinkingOption(&m, tc.req)
		if m.thinkWire() != tc.want {
			t.Errorf("OpenAI %v -> thinkWire=%d, want %d", tc.req, m.thinkWire(), tc.want)
		}
	}

	// 3. Anthropic /v1/messages
	for _, tc := range []struct {
		name      string
		thinking  string
		outputCfg string
		want      int
	}{
		{"omitted_defaults_medium", "", "", thinkingMedium},
		{"disabled_off", `{"type":"disabled"}`, "", thinkingNormal},
		{"adaptive_default_medium", `{"type":"adaptive"}`, "", thinkingMedium},
		{"adaptive_effort_low", `{"type":"adaptive"}`, `{"effort":"low"}`, thinkingNormal},
		{"adaptive_effort_high", `{"type":"adaptive"}`, `{"effort":"high"}`, thinkingExtended},
		{"enabled_default_high", `{"type":"enabled"}`, "", thinkingExtended},
		{"enabled_budget_4096_med", `{"type":"enabled","budget_tokens":4096}`, "", thinkingMedium},
		{"enabled_budget_16000_high", `{"type":"enabled","budget_tokens":16000}`, "", thinkingExtended},
		{"output_config_only_low", "", `{"effort":"low"}`, thinkingNormal},
	} {
		m := Models["gemini-4-neon"]
		applyAnthropicThinkingOption(&m, json.RawMessage(tc.thinking), json.RawMessage(tc.outputCfg))
		if m.thinkWire() != tc.want {
			t.Errorf("Anthropic %s -> thinkWire=%d, want %d", tc.name, m.thinkWire(), tc.want)
		}
	}

	// 4. Gemini /v1beta
	intPtr := func(v int) *int { return &v }
	for _, tc := range []struct {
		name   string
		level  string
		budget *int
		want   int
	}{
		{"omitted_defaults_medium", "", nil, thinkingMedium},
		{"level_none", "NONE", nil, thinkingNormal},
		{"level_low", "LOW", nil, thinkingNormal},
		{"level_medium", "MEDIUM", nil, thinkingMedium},
		{"level_high", "HIGH", nil, thinkingExtended},
		{"budget_0_off", "", intPtr(0), thinkingNormal},
		{"budget_minus1_dynamic_med", "", intPtr(-1), thinkingMedium},
		{"budget_2048_med", "", intPtr(2048), thinkingMedium},
		{"budget_12000_high", "", intPtr(12000), thinkingExtended},
	} {
		m := Models["gemini-4-neon"]
		applyGeminiThinkingOption(&m, tc.level, tc.budget)
		if m.thinkWire() != tc.want {
			t.Errorf("Gemini %s -> thinkWire=%d, want %d", tc.name, m.thinkWire(), tc.want)
		}
	}

	// 5. Flash-Lite 保持普通档，不受默认 Medium 影响
	lite := Models["gemini-3.5-flash-lite"]
	applyOpenAIThinkingOption(&lite, map[string]interface{}{"reasoning_effort": "high"})
	if lite.thinkWire() != thinkingNormal {
		t.Fatalf("flash-lite must stay normal (1), got %d", lite.thinkWire())
	}
}

func TestChatBranchRelaxesProxyAndFallsBackFreshOnKDNZrError(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "branch-fallback-acct")
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "bf-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	var branchCalled, freshCalled int
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if r.URL.Query().Get("rpcids") == branchConversationRPC {
			branchCalled++
			// 模拟旧网页会话已被手动删除导致 KDNZr 失败
			return &http.Response{StatusCode: 500, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("gone")), Request: r}, nil
		}
		freshCalled++
		body := conversationTestRawWithIDs(t, "recovered fresh", "c_fresh_1", "r_fresh_1", "rc_fresh_1")
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})

	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	mc := Models["gemini-4-neon"]
	setThinkingWire(&mc, thinkingMedium)
	scope := convScopeKey(mc, nil, nil, "")
	turn0 := []map[string]any{
		{"role": "user", "content": "hello"},
		{"role": "assistant", "content": "world"},
	}
	keys0 := convPrefixKeysWithTools(turn0, scope, false, nil)
	// 故意放一个不同的旧 proxyID/proxyURL：必须不再因代理变化被提前拦住，而是尝试 KDNZr 并在 KDNZr 500 时平滑回退新会话
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_old_deleted", rid: "r_old_1", rcid: "rc_old_1", turn: 1,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id,
		proxyID: 12345, proxyURL: "http://127.0.0.1:9999", archived: true,
		modelHex: mc.HexID, modelMode: mc.Mode, thinkWire: mc.thinkWire(),
	})

	turn1 := append(append([]map[string]any{}, turn0...), map[string]any{"role": "user", "content": "next"})
	text, _, _, err := callGeminiConv(turn1, mc, nil, nil, nil, nil)
	if err != nil || text != "recovered fresh" {
		t.Fatalf("KDNZr failure should seamlessly fall back to fresh session, got text=%q err=%v", text, err)
	}
	if branchCalled != 1 || freshCalled != 1 {
		t.Fatalf("expected 1 KDNZr attempt + 1 fresh fallback, got branch=%d fresh=%d", branchCalled, freshCalled)
	}
}

func TestThirtyDayTTLSQLiteHydrationAndPerCIDSlidingSweep(t *testing.T) {
	// 1. 默认值与校验范围（30 天默认，最高 90 天）
	dc := defaultConfig()
	if dc.ConvTTLMin != 43200 {
		t.Fatalf("unexpected defaults: ConvTTLMin=%d", dc.ConvTTLMin)
	}
	rc := RuntimeConfig{
		RetryAttempts: dc.RetryAttempts, RetryDelaySec: dc.RetryDelaySec, RequestTimeout: dc.RequestTimeout,
		DefaultModel: dc.DefaultModel, PerIPConcurrent: dc.PerIPConcurrent, PerIPRPM: dc.PerIPRPM, PerIPRPH: dc.PerIPRPH,
		RetentionDays: dc.RetentionDays, Impersonate: dc.Impersonate, GeminiBL: dc.GeminiBL,
		ProxyCooldownMin: dc.ProxyCooldownMin, MaxPromptBytes: dc.MaxPromptBytes,
		StrictModelMinQuotaPct: dc.StrictModelMinQuotaPct, StrictModelCooldownMin: dc.StrictModelCooldownMin,
		RotateIntervalMin: dc.RotateIntervalMin, ThoughtsTokenMultiplier: dc.ThoughtsTokenMultiplier,
		TaskThoughtsTokenMultiplier: dc.TaskThoughtsTokenMultiplier,
		ConvTTLMin: 43200,
	}
	if err := validateRuntimeConfig(rc); err != nil {
		t.Fatalf("30d TTL must be valid: %v", err)
	}
	rc.ConvTTLMin = 129600
	if err := validateRuntimeConfig(rc); err != nil {
		t.Fatalf("90d TTL must be valid: %v", err)
	}
	rc.ConvTTLMin = 129601
	if err := validateRuntimeConfig(rc); err == nil {
		t.Fatal(">90d TTL must be rejected")
	}

	// 2. 内存热缓存超 convMax 换出登录态锚点时：不得删 SQLite、不得提前删远端网页会话，按需查库仍可命中
	resetConversationTestState(t)
	id := addTestAccount(t, "ttl30d-acct")
	acct := accountByID(id)
	oldMax := convMax
	convMax = 2
	t.Cleanup(func() { convMax = oldMax })

	var delMu sync.Mutex
	var deletedCIDs []string
	oldDel := scheduleConvDelete
	scheduleConvDelete = func(st convState) {
		delMu.Lock()
		deletedCIDs = append(deletedCIDs, st.cid)
		delMu.Unlock()
	}
	t.Cleanup(func() { scheduleConvDelete = oldDel })

	rtMu.Lock()
	rtVal.ConvTTLMin = 43200 // 30 days
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	for i := 1; i <= 4; i++ {
		convPut(fmt.Sprintf("k_%d", i), &convState{
			cid: fmt.Sprintf("c_keep_%d", i), rid: fmt.Sprintf("r_%d", i), rcid: fmt.Sprintf("rc_%d", i),
			turn: 1, cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie),
			isLogin: true, accountID: id, archived: true,
			modelHex: hexNeon4, modelMode: 3, thinkWire: thinkingMedium,
		})
		time.Sleep(2 * time.Millisecond)
	}
	delMu.Lock()
	if len(deletedCIDs) != 0 {
		delMu.Unlock()
		t.Fatalf("RAM cache eviction must NOT delete persisted 30d web chats, deleted=%v", deletedCIDs)
	}
	delMu.Unlock()

	// k_1 已被挤出内存热缓存，但 convTakeForModel 必须从 SQLite 自动回填并命中它
	convMu.Lock()
	_, inRAM := convStore["k_1"]
	convMu.Unlock()
	if inRAM {
		t.Fatal("expected k_1 to be evicted from small RAM cache")
	}
	got, prefix := convTakeForModel([]string{"k_1", "k_next"}, Models["gemini-4-neon"])
	if got == nil || prefix != 1 || got.cid != "c_keep_1" || !got.archived {
		t.Fatalf("SQLite on-demand hydration failed for evicted k_1: got=%+v prefix=%d", got, prefix)
	}

	// 3. 按 cid 维度滑动过期：c_keep_1 有 1 条旧轮次(>30d) + 1 条近期活跃轮次(<30d) -> 绝不能删 c_keep_1；
	//    c_keep_2 全部轮次都 >30d -> convSweep 必须删库并触发一次远端自动删除。
	oldTS := time.Now().Add(-31 * 24 * time.Hour).Unix()
	recentTS := time.Now().Add(-1 * time.Hour).Unix()
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE prefix_key='k_1'`, oldTS)
	convPut("k_1_t2", &convState{
		cid: "c_keep_1", rid: "r_1_t2", rcid: "rc_1_t2", turn: 2,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id,
	})
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE prefix_key='k_1'`, oldTS)
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE prefix_key='k_1_t2'`, recentTS)
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE cid='c_keep_2'`, oldTS)
	convMu.Lock()
	if st, ok := convStore["k_1"]; ok {
		st.updated = time.Unix(oldTS, 0)
	}
	if st, ok := convStore["k_1_t2"]; ok {
		st.updated = time.Unix(recentTS, 0)
	}
	if st, ok := convStore["k_2"]; ok {
		st.updated = time.Unix(oldTS, 0)
	}
	convMu.Unlock()

	convSweep()

	delMu.Lock()
	gotDel := append([]string(nil), deletedCIDs...)
	delMu.Unlock()
	if len(gotDel) != 1 || gotDel[0] != "c_keep_2" {
		t.Fatalf("expected only fully-expired c_keep_2 deleted by convSweep, got %v", gotDel)
	}
}

// TestAnonFirstAndFallbackAnonWithDefaultMediumThinking 回归验证：
//  1. 开启 anon_first 时，gemini-3.6-flash 未显式指定思考档位不强行加 Medium，保持匿名优先；
//     显式指定 reasoning_effort="medium" 或请求 gemini-4-neon 时才走登录态。
//  2. 开启 fallback_anon 且池内 cookie 全部失效时，自动补默认 Medium 的 gemini-3.6-flash
//     允许在单轮/多轮路径回落匿名并重置 thinkWire=1；显式指定 high 或登录专属模型仍拒绝降级。
func TestAnonFirstAndFallbackAnonWithDefaultMediumThinking(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "dead-cookie-acct")
	t.Cleanup(func() { invalidateXSRF(accountByID(id).Cookie) })

	// 1. anon_first=true
	rtMu.Lock()
	rtVal.AnonFirst = true
	rtVal.FallbackAnon = false
	rtMu.Unlock()

	flashDefault := Models["gemini-3.6-flash"]
	applyOpenAIThinkingOption(&flashDefault, map[string]interface{}{})
	if flashDefault.thinkWire() != thinkingNormal || flashDefault.DefaultThinking {
		t.Fatalf("anon_first must keep default flash at normal(1), got wire=%d default=%v", flashDefault.thinkWire(), flashDefault.DefaultThinking)
	}
	if !anonFirstEligible(flashDefault, false) {
		t.Fatal("anon_first flash default must remain anonFirstEligible")
	}

	flashExplicit := Models["gemini-3.6-flash"]
	applyOpenAIThinkingOption(&flashExplicit, map[string]interface{}{"reasoning_effort": "medium"})
	if flashExplicit.thinkWire() != thinkingMedium || flashExplicit.DefaultThinking {
		t.Fatalf("explicit medium on flash under anon_first must apply medium(4), got wire=%d default=%v", flashExplicit.thinkWire(), flashExplicit.DefaultThinking)
	}
	if anonFirstEligible(flashExplicit, false) {
		t.Fatal("explicit medium on flash must require login even under anon_first")
	}

	neonDefault := Models["gemini-4-neon"]
	applyOpenAIThinkingOption(&neonDefault, map[string]interface{}{})
	if neonDefault.thinkWire() != thinkingMedium || !neonDefault.DefaultThinking {
		t.Fatalf("neon under anon_first still requires login and defaults to medium(4), got wire=%d default=%v", neonDefault.thinkWire(), neonDefault.DefaultThinking)
	}
	if anonFirstEligible(neonDefault, false) {
		t.Fatal("neon must not be anonFirstEligible")
	}

	// 2. fallback_anon=true: cookie 取 XSRF 返回 401，验证单轮 & 多轮均允许默认 flash 退回匿名(think=1)
	var seenThinks []float64
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		if strings.Contains(r.URL.Path, "StreamGenerate") {
			rawBody, _ := io.ReadAll(r.Body)
			vals, _ := url.ParseQuery(string(rawBody))
			var outer, inner []any
			_ = json.Unmarshal([]byte(vals.Get("f.req")), &outer)
			_ = json.Unmarshal([]byte(outer[1].(string)), &inner)
			seenThinks = append(seenThinks, inner[80].(float64))
			body := conversationTestRawWithIDs(t, "anon ok", "c_anon_1", "r_anon_1", "rc_anon_1")
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
		}
		// 模拟登录态取 XSRF 401 失效（匿名初始化页无需 cookie 直接给 200）
		if r.Header.Get("Cookie") != "" {
			return &http.Response{StatusCode: 401, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("unauthorized")), Request: r}, nil
		}
		return &http.Response{
			StatusCode: 200,
			Header:     http.Header{"Set-Cookie": []string{"NID=anon_test_cookie"}},
			Body:       io.NopCloser(strings.NewReader(`{"SNlM0e":"anon-xsrf"}`)),
			Request:    r,
		}, nil
	})
	rtMu.Lock()
	rtVal.AnonFirst = false
	rtVal.FallbackAnon = true
	rtVal.MultiTurn = true
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	flashFB := Models["gemini-3.6-flash"]
	applyOpenAIThinkingOption(&flashFB, map[string]interface{}{})
	if !flashFB.DefaultThinking || !modelCanFallbackAnon(flashFB) {
		t.Fatalf("default flash must be eligible for fallback_anon: %+v", flashFB)
	}
	if modelCanFallbackAnon(flashExplicit) {
		t.Fatal("explicit thinking flash must NOT allow fallback_anon")
	}
	if modelCanFallbackAnon(neonDefault) {
		t.Fatal("login-only neon must NOT allow fallback_anon")
	}

	// 单轮路径（streamGenerateWithFilesCtx）
	res, err := streamGenerateWithFilesCtx(context.Background(), "hi", "hi", flashFB, nil, nil, nil)
	if err != nil || res == nil || !strings.Contains(res.Raw, "anon ok") {
		t.Fatalf("single-turn fallback_anon for default flash failed: res=%+v err=%v", res, err)
	}
	// 多轮路径（callGeminiConv）
	// 重新启用被 401 标记的测试账号，测多轮首轮 cookie 失效回落匿名
	_, _ = dbw.Exec(`UPDATE accounts SET status='enabled', fail_count=0 WHERE id=?`, id)
	txt, _, _, err := callGeminiConv([]map[string]any{{"role": "user", "content": "hi multi"}}, flashFB, nil, nil, nil, nil)
	if err != nil || txt != "anon ok" {
		t.Fatalf("multi-turn fallback_anon for default flash failed: txt=%q err=%v", txt, err)
	}
	if len(seenThinks) != 2 || seenThinks[0] != 1 || seenThinks[1] != 1 {
		t.Fatalf("fallback_anon must reset DefaultThinking to normal(1), saw inner[80]=%v", seenThinks)
	}

	// 显式要求 high 的 flash 即使开启 fallback_anon 也不能静默降级匿名
	_, _ = dbw.Exec(`UPDATE accounts SET status='enabled', fail_count=0 WHERE id=?`, id)
	flashHigh := Models["gemini-3.6-flash"]
	applyOpenAIThinkingOption(&flashHigh, map[string]interface{}{"reasoning_effort": "high"})
	if _, err := streamGenerateWithFilesCtx(context.Background(), "hi", "hi", flashHigh, nil, nil, nil); err == nil {
		t.Fatal("explicit high thinking on flash must fail instead of falling back to anonymous")
	}
}

// TestGeminiV1BetaScopeNormalizesModelPath 回归验证：
// Gemini 原生 /v1beta/models/<model>:generateContent 与 :streamGenerateContent
// 切换模型时共享同一个 requestScope，不会破坏跨模型分支命中。
func TestGeminiV1BetaScopeNormalizesModelPath(t *testing.T) {
	r1, _ := http.NewRequest("POST", "http://localhost/v1beta/models/gemini-4-neon:streamGenerateContent", nil)
	r2, _ := http.NewRequest("POST", "http://localhost/v1beta/models/gemini-4-hydrogen:generateContent", nil)
	r3, _ := http.NewRequest("POST", "http://localhost/v1/models/gemini-4-neon:generateContent", nil)
	r4, _ := http.NewRequest("POST", "http://localhost/v1/models/gemini-4-hydrogen:streamGenerateContent", nil)

	s1 := conversationRequestScope(r1, "", "")
	s2 := conversationRequestScope(r2, "", "")
	s3 := conversationRequestScope(r3, "", "")
	s4 := conversationRequestScope(r4, "", "")
	if s1 == "" || s1 != s2 {
		t.Fatalf("v1beta model paths must normalize to identical scope, got s1=%q s2=%q", s1, s2)
	}
	if s3 == "" || s3 != s4 || s3 == s1 {
		t.Fatalf("v1 model paths must normalize together and differ from v1beta, got s1=%q s3=%q s4=%q", s1, s3, s4)
	}
}

// TestConvSweepPreservesFreshSidecarAndSQLiteRows 回归验证：
// convUpdateSidecarBase 会按 cid 刷新所有同 cid 轮次的活跃时间，
// convSweep 不会把刚被 sidecar 或并发请求续活的 cid 误删。
func TestConvSweepPreservesFreshSidecarAndSQLiteRows(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "sweep-sidecar-acct")
	acct := accountByID(id)

	var delMu sync.Mutex
	var deleted []string
	oldDel := scheduleConvDelete
	scheduleConvDelete = func(st convState) {
		delMu.Lock()
		deleted = append(deleted, st.cid)
		delMu.Unlock()
	}
	t.Cleanup(func() { scheduleConvDelete = oldDel })

	rtMu.Lock()
	rtVal.ConvTTLMin = 43200
	rtVal.AutoDeleteConversation = true
	rtMu.Unlock()

	convPut("k_side_t1", &convState{
		cid: "c_side_live", rid: "r_1", rcid: "rc_1", turn: 1,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id, archived: true,
	})
	convPut("k_side_head", &convState{
		cid: "c_side_live", rid: "r_2", rcid: "rc_2", turn: 2,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id,
	})
	oldTS := time.Now().Add(-31 * 24 * time.Hour).Unix()
	_, _ = dbw.Exec(`UPDATE conversations SET updated_at=? WHERE cid='c_side_live'`, oldTS)
	convMu.Lock()
	convStore["k_side_t1"].updated = time.Unix(oldTS, 0)
	convStore["k_side_head"].updated = time.Unix(oldTS, 0)
	convMu.Unlock()

	// sidecar 推进 head：必须把同 cid 的 k_side_t1 与 SQLite 行一并续活
	if !convUpdateSidecarBase("k_side_head", &convState{
		cid: "c_side_live", rid: "r_3", rcid: "rc_3", turn: 3,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id,
	}, nil, "done") {
		t.Fatal("convUpdateSidecarBase unexpectedly returned false")
	}

	convSweep()
	delMu.Lock()
	got := append([]string(nil), deleted...)
	delMu.Unlock()
	if len(got) != 0 {
		t.Fatalf("convSweep must not delete cid refreshed by convUpdateSidecarBase, deleted=%v", got)
	}
	convMu.Lock()
	_, hasT1 := convStore["k_side_t1"]
	_, hasHead := convStore["k_side_head"]
	convMu.Unlock()
	if !hasT1 || !hasHead {
		t.Fatalf("both rows of live cid must remain in RAM after sweep: hasT1=%v hasHead=%v", hasT1, hasHead)
	}
}

// TestCrossModelBranchRespectsStrictModelCooldownAndMigratesAccount 回归验证：
//  1. 原账号对目标模型处于 strict_model 冷却期且有其他可用号时，跨模型切换直接放弃旧账号迁移到健康号；
//  2. 原账号未冷却但跨模型分支后上游仍回报旧模型（静默降级）时，auto 模式识别为新模型降级（非同模型续接）并切号。
func TestCrossModelBranchRespectsStrictModelCooldownAndMigratesAccount(t *testing.T) {
	resetConversationTestState(t)
	a1 := addTestAccount(t, "cool-a1")
	a2 := addTestAccount(t, "healthy-a2")
	acct1, acct2 := accountByID(a1), accountByID(a2)

	oldFetch := fetchAccountQuotaFn
	oldReset := quotaResetFn
	t.Cleanup(func() {
		fetchAccountQuotaFn = oldFetch
		quotaResetFn = oldReset
		downgradeMu.Lock()
		downgradeUntil = map[downgradeKey]time.Time{}
		downgradeMu.Unlock()
	})
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2000, Full: 2400, UsedRatio: 0.16, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2200, Full: 2400, UsedRatio: 0.08, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) { return getAccountQuotaSnapshot(id), nil }
	quotaResetFn = func(id int64) (time.Time, bool) { return time.Time{}, false }

	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.StrictModelMode = strictModeAuto
	rtVal.StrictModelCooldownMin = 15
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	hydro := Models["gemini-4-hydrogen"]
	setThinkingWire(&hydro, thinkingMedium)
	neon := Models["gemini-4-neon"]
	setThinkingWire(&neon, thinkingMedium)
	scope := convScopeKey(hydro, nil, nil, "")

	seedHydroOnA1 := func(turnUser string) []map[string]any {
		base := []map[string]any{
			{"role": "user", "content": turnUser},
			{"role": "assistant", "content": "hydro answer"},
		}
		keys := convPrefixKeysWithTools(base, scope, false, nil)
		convPut(keys[len(keys)-1], &convState{
			cid: "c_hydro_a1", rid: "r_h1", rcid: "rc_h1", turn: 1,
			cookie: acct1.Cookie, sapisid: extractSAPISID(acct1.Cookie), isLogin: true, accountID: a1,
			modelHex: hydro.HexID, modelMode: hydro.Mode, thinkWire: hydro.thinkWire(),
		})
		return append(base, map[string]any{"role": "user", "content": "switch to neon"})
	}

	// 场景 1: a1 已对 4 Neon 冷却 -> 必须直接跳过 a1 并在 a2 上起新会话（绝不向 a1 发 KDNZr）
	downgradeMu.Lock()
	downgradeUntil[downgradeKey{a1, neon.Upstream}] = now.Add(10 * time.Minute)
	downgradeMu.Unlock()

	var usedAccounts []int64
	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		usedAccounts = append(usedAccounts, conv.accountID)
		if conv.cid != "" {
			t.Errorf("cooling account branch should have been dropped, got cid=%q on acct=%d", conv.cid, conv.accountID)
		}
		return &StreamResult{
			Raw:           makeModelReplyRaw("c_neon_a2", "r_n2", "rc_n2", "neon on a2", "4 Neon"),
			AccountID:     conv.accountID,
			UpstreamModel: "4 Neon",
		}, nil
	}

	hist1 := seedHydroOnA1("case1")
	txt, _, _, err := callGeminiConv(hist1, neon, nil, nil, nil, nil)
	if err != nil || txt != "neon on a2" {
		t.Fatalf("case1 failed: txt=%q err=%v", txt, err)
	}
	if len(usedAccounts) != 1 || usedAccounts[0] != a2 {
		t.Fatalf("case1 must migrate directly to healthy a2 (%d), used=%v", a2, usedAccounts)
	}

	// 场景 2: a1 未冷却，跨模型切到 4 Neon 时走分支但上游回报 "4 Hydrogen" -> 必须识别为降级（isContinuation=false）并切到 a2
	downgradeMu.Lock()
	downgradeUntil = map[downgradeKey]time.Time{}
	downgradeMu.Unlock()
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct1.Cookie, acct1.AuthUser)] = xsrfEntry{token: "a1-xsrf", fetched: time.Now()}
	xsrfCache[xsrfKey(acct2.Cookie, acct2.AuthUser)] = xsrfEntry{token: "a2-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct1.Cookie); invalidateXSRF(acct2.Cookie) })

	runConversationTurn = oldRun
	var streamAccts []int64
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		switch r.URL.Query().Get("rpcids") {
		case branchConversationRPC:
			meta := make([]any, 18)
			meta[0] = "c_branched_a1"
			meta[16] = []any{"r_b1", "c_hydro_a1", "r_h1"}
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(conversationTestRPC(t, branchConversationRPC, []any{meta}))), Request: r}, nil
		case "hNvQHb":
			row := []any{[]any{"c_branched_a1", "r_b1"}, nil, nil, []any{[]any{[]any{"rc_b1"}}, nil, nil, "rc_b1"}}
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(conversationTestRPC(t, "hNvQHb", []any{[]any{row}}))), Request: r}, nil
		default:
			if strings.Contains(r.Header.Get("Cookie"), acct1.Cookie) {
				streamAccts = append(streamAccts, a1)
				// a1 上分支后仍静默降级为 4 Hydrogen
				raw := makeModelReplyRaw("c_branched_a1", "r_b2", "rc_b2", "downgraded hydro", "4 Hydrogen")
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(raw)), Request: r}, nil
			}
			streamAccts = append(streamAccts, a2)
			raw := makeModelReplyRaw("c_fresh_a2", "r_f2", "rc_f2", "real neon on a2", "4 Neon")
			return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(raw)), Request: r}, nil
		}
	})
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.StrictModelMode = strictModeAuto
	rtVal.StrictModelCooldownMin = 15
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	hist2 := seedHydroOnA1("case2")
	txt2, _, _, err := callGeminiConv(hist2, neon, nil, nil, nil, nil)
	if err != nil || txt2 != "real neon on a2" {
		t.Fatalf("case2 cross-model downgrade must fail over to a2, got txt=%q err=%v accts=%v", txt2, err, streamAccts)
	}
	if len(streamAccts) < 2 || streamAccts[len(streamAccts)-1] != a2 {
		t.Fatalf("case2 expected failover from a1(%d) to a2(%d), got %v", a1, a2, streamAccts)
	}
}

// TestConvHydrateKeysSkipsDBOnHotRAMAndBoundsConvMax 回归验证：
//  1. 最新候选前缀已在 RAM 中时，convHydrateKeys 不查 SQLite（不会把更早的冷前缀拉回 RAM）；
//  2. 从 SQLite 回填冷前缀后，convStore 大小严格受 convMax 上界约束。
func TestConvHydrateKeysSkipsDBOnHotRAMAndBoundsConvMax(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "hydrate-acct")
	acct := accountByID(id)
	oldMax := convMax
	convMax = 2
	t.Cleanup(func() { convMax = oldMax })

	// 写入 3 条记录：k_old 被挤出 RAM，k_mid / k_hot 留在 RAM
	for _, k := range []string{"k_old", "k_mid", "k_hot"} {
		convPut(k, &convState{
			cid: "c_" + k, rid: "r_" + k, rcid: "rc_" + k, turn: 1,
			cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id, archived: true,
		})
		time.Sleep(2 * time.Millisecond)
	}

	// 1. k_hot 已是 keys[len-2] 且在 RAM 中 -> convHydrateKeys 不应回填 k_old
	convHydrateKeys([]string{"k_old", "k_hot", "k_current"})
	convMu.Lock()
	_, oldLoaded := convStore["k_old"]
	convMu.Unlock()
	if oldLoaded {
		t.Fatal("hot RAM hit at keys[len-2] must skip SQLite lookup for older keys")
	}

	// 2. rewind 查 k_old（不在 RAM 中）-> 回填 k_old 后 RAM 仍必须 <= convMax (2)
	convHydrateKeys([]string{"k_old", "k_rewind"})
	convMu.Lock()
	_, oldLoaded = convStore["k_old"]
	sz := len(convStore)
	convMu.Unlock()
	if !oldLoaded {
		t.Fatal("expected k_old to be hydrated from SQLite on rewind")
	}
	if sz > convMax {
		t.Fatalf("convStore exceeded convMax (%d) after hydration: len=%d", convMax, sz)
	}
}

// TestDifferentModelSidecarDoesNotFreezeMainHead 回归验证：
// 后台 Hermes sidecar 若以不同模型/思考档位命中主线活跃头节点，不得把主线冻结为 archived，
// 主线下一轮仍可直接就地续接原 cid。
func TestDifferentModelSidecarDoesNotFreezeMainHead(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "sidecar-freeze-acct")
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "sf-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	neonMed := Models["gemini-4-neon"]
	setThinkingWire(&neonMed, thinkingMedium)
	hydroLow := Models["gemini-4-hydrogen"]
	setThinkingWire(&hydroLow, thinkingNormal)

	scope := convScopeKey(neonMed, nil, nil, "")
	mainBase := []map[string]any{
		{"role": "user", "content": "main u1"},
		{"role": "assistant", "content": "main a1"},
	}
	baseKeys := convPrefixKeysWithTools(mainBase, scope, false, nil)
	baseKey := baseKeys[len(baseKeys)-1]
	convPut(baseKey, &convState{
		cid: "c_main_live", rid: "r_m1", rcid: "rc_m1", turn: 1,
		cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: id,
		modelHex: neonMed.HexID, modelMode: neonMed.Mode, thinkWire: neonMed.thinkWire(),
	})

	// 模拟不同模型的 Hermes sidecar（前缀匹配 baseKey，但模型为 hydroLow 且 isSidecarDelta=true）
	sidecarHist := append(append([]map[string]any{}, mainBase...), map[string]any{
		"role":    "user",
		"content": "Review the previous turn and summarize memory facts.",
	})
	sideKeys := convPrefixKeysWithTools(sidecarHist, scope, false, nil)
	convMu.Lock()
	got, prefix, _, _, _, _, _ := convTakeLocked(sideKeys, hydroLow, func(int) bool { return true }, nil)
	baseAfter := convStore[baseKey]
	convMu.Unlock()
	if got != nil || prefix != 0 {
		t.Fatalf("different-model sidecar should not adopt or branch active main head, got=%+v prefix=%d", got, prefix)
	}
	if baseAfter == nil || baseAfter.archived {
		t.Fatalf("different-model sidecar must NOT freeze main head: %+v", baseAfter)
	}

	// 主线下一轮（同模型 neonMed）仍应直接原地续接 c_main_live（非 archived）
	mainNext := append(append([]map[string]any{}, mainBase...), map[string]any{"role": "user", "content": "main u2"})
	nextKeys := convPrefixKeysWithTools(mainNext, scope, false, nil)
	gotMain, prefixMain := convTakeForModel(nextKeys, neonMed)
	if gotMain == nil || prefixMain != len(mainBase) || gotMain.cid != "c_main_live" || gotMain.archived {
		t.Fatalf("main thread should still continue c_main_live in-place, got=%+v prefix=%d", gotMain, prefixMain)
	}
}

// TestMySQLSchemaConversationsCIDIndex 回归验证：
// MySQL schema 中 conversations.cid 使用 VARCHAR(128) 且索引语句不含不兼容的 IF NOT EXISTS。
func TestMySQLSchemaConversationsCIDIndex(t *testing.T) {
	stmts := schemaStatements(dialectMySQL)
	var sawTable, sawIdx bool
	for _, s := range stmts {
		if strings.Contains(s, "CREATE TABLE IF NOT EXISTS conversations") {
			sawTable = true
			if !strings.Contains(strings.Join(strings.Fields(s), " "), "cid VARCHAR(128) NOT NULL") {
				t.Fatalf("MySQL conversations table must use cid VARCHAR(128) NOT NULL:\n%s", s)
			}
		}
		if strings.Contains(s, "idx_conversations_cid") {
			sawIdx = true
			if strings.Contains(strings.ToUpper(s), "IF NOT EXISTS") {
				t.Fatalf("MySQL CREATE INDEX must not use IF NOT EXISTS:\n%s", s)
			}
		}
	}
	if !sawTable || !sawIdx {
		t.Fatalf("expected conversations table and idx_conversations_cid in MySQL schema (table=%v idx=%v)", sawTable, sawIdx)
	}
}

// TestSessionAwareThoughtsMultiplierAcrossAllProtocols 验证：
// OpenAI / Anthropic / Gemini 三协议均按本次会话实际是否为 Task Session 自动选用
// ThoughtsTokenMultiplier（默认 3x）与 TaskThoughtsTokenMultiplier（默认 10x），且支持分别自定义。
func TestSessionAwareThoughtsMultiplierAcrossAllProtocols(t *testing.T) {
	old := rtCfg()
	t.Cleanup(func() { rtMu.Lock(); rtVal = old; rtMu.Unlock() })

	rtMu.Lock()
	rtVal.ThoughtsTokenMultiplier = 3
	rtVal.TaskThoughtsTokenMultiplier = 10
	rtMu.Unlock()

	const prompt = "hello world"
	const reply = "final answer"
	const thought = "step one analyze constraints and compare options"
	rawThoughtTokens := countTokens(thought)
	rawReplyTokens := countTokens(reply)

	chatRes := &StreamResult{Reasoning: thought, TaskSession: false}
	taskRes := &StreamResult{Reasoning: thought, TaskSession: true}

	// 1. OpenAI: reasoning_tokens 按 Chat 3x / Task 10x 放大，completion_tokens 保持仅正文
	uChatOAI := usageOf(prompt, reply, chatRes)
	uTaskOAI := usageOf(prompt, reply, taskRes)
	if uChatOAI["reasoning_tokens"] != rawThoughtTokens*3 || uChatOAI["completion_tokens"] != rawReplyTokens {
		t.Fatalf("OpenAI chat usage mismatch: got=%v want reasoning=%d completion=%d", uChatOAI, rawThoughtTokens*3, rawReplyTokens)
	}
	if uTaskOAI["reasoning_tokens"] != rawThoughtTokens*10 || uTaskOAI["completion_tokens"] != rawReplyTokens {
		t.Fatalf("OpenAI task usage mismatch: got=%v want reasoning=%d completion=%d", uTaskOAI, rawThoughtTokens*10, rawReplyTokens)
	}

	// 2. Anthropic: output_tokens = 正文/工具 token + 按会话形态放大后的思考 token
	outChatAnth := anthropicOutputTokens(reply, thought, nil, false)
	outTaskAnth := anthropicOutputTokens(reply, thought, nil, true)
	if outChatAnth != rawReplyTokens+rawThoughtTokens*3 {
		t.Fatalf("Anthropic chat output_tokens=%d, want %d", outChatAnth, rawReplyTokens+rawThoughtTokens*3)
	}
	if outTaskAnth != rawReplyTokens+rawThoughtTokens*10 {
		t.Fatalf("Anthropic task output_tokens=%d, want %d", outTaskAnth, rawReplyTokens+rawThoughtTokens*10)
	}

	// 3. Gemini 原生: newGeminiTurn 传递 TaskSession，geminiUsage 按 Chat 3x / Task 10x 放大
	uChatGem := geminiUsage(prompt, newGeminiTurn(reply, nil, chatRes))
	uTaskGem := geminiUsage(prompt, newGeminiTurn(reply, nil, taskRes))
	if uChatGem["thoughtsTokenCount"] != rawThoughtTokens*3 {
		t.Fatalf("Gemini chat thoughtsTokenCount=%d, want %d", uChatGem["thoughtsTokenCount"], rawThoughtTokens*3)
	}
	if uTaskGem["thoughtsTokenCount"] != rawThoughtTokens*10 {
		t.Fatalf("Gemini task thoughtsTokenCount=%d, want %d", uTaskGem["thoughtsTokenCount"], rawThoughtTokens*10)
	}

	// 4. 分别自定义配置值时三协议同步生效
	rtMu.Lock()
	rtVal.ThoughtsTokenMultiplier = 4
	rtVal.TaskThoughtsTokenMultiplier = 12
	rtMu.Unlock()
	if got := usageOf(prompt, reply, chatRes)["reasoning_tokens"]; got != rawThoughtTokens*4 {
		t.Fatalf("custom chat multiplier failed on OpenAI: got %d want %d", got, rawThoughtTokens*4)
	}
	if got := anthropicOutputTokens(reply, thought, nil, true); got != rawReplyTokens+rawThoughtTokens*12 {
		t.Fatalf("custom task multiplier failed on Anthropic: got %d want %d", got, rawReplyTokens+rawThoughtTokens*12)
	}
	if got := geminiUsage(prompt, newGeminiTurn(reply, nil, taskRes))["thoughtsTokenCount"]; got != rawThoughtTokens*12 {
		t.Fatalf("custom task multiplier failed on Gemini: got %d want %d", got, rawThoughtTokens*12)
	}
}

// TestPostUpstreamFailureArchivesParentAnchorInsteadOfRewindingBeforeImage 回归验证：
// Turn 2 上传图片并成功提交（r_2）后，若 Turn 3 发往上游遭遇 inner[31] 出错话术失败：
//  1. 不得丢弃 r_2 锚点，也不得触发 autodel 删掉原会话；
//  2. 将 r_2 置为 archived=true 保留在 convStore；
//  3. 客户端重试 Turn 3 时必须命中 r_2（图片之后）做 KDNZr 分支，绝不退回 Turn 1 重复上传图片。
func TestPostUpstreamFailureArchivesParentAnchorInsteadOfRewindingBeforeImage(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "post-upstream-img-acct")
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "puf-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	var delMu sync.Mutex
	var deletedCIDs []string
	oldDel := scheduleConvDelete
	scheduleConvDelete = func(st convState) {
		delMu.Lock()
		deletedCIDs = append(deletedCIDs, st.cid)
		delMu.Unlock()
	}
	t.Cleanup(func() { scheduleConvDelete = oldDel })

	var branchRID string
	var seenPendingLens []int
	seq := 0
	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		seq++
		seenPendingLens = append(seenPendingLens, len(pending))
		switch seq {
		case 1:
			conv.cid, conv.rid, conv.rcid, conv.turn = "c_0123456789abcdef", "r_1", "rc_1", 1
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "ans1", conv.cid, conv.rid, conv.rcid), AccountID: id}, nil
		case 2:
			conv.rid, conv.rcid, conv.turn = "r_2", "rc_2", 2
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "ans2_saw_image", conv.cid, conv.rid, conv.rcid), AccountID: id}, nil
		case 3:
			// Turn 3 首次尝试：发往上游后撞 inner[31] 失败（非 preUpstream）
			conv.preUpstream = false
			return &StreamResult{AccountID: id}, errUpstreamFailureReply
		default:
			// Turn 3 重试：必须命中 archived 的 r_2（图片之后），不再携带 Turn 2 的图片
			if !conv.archived {
				t.Errorf("retry after post-upstream failure must branch from archived anchor, got archived=false")
			}
			branchRID = conv.rid
			conv.cid, conv.rid, conv.rcid, conv.turn = "c_branched_after_img", "r_3", "rc_3", 3
			return &StreamResult{Raw: conversationTestRawWithIDs(t, "ans3_recovered", conv.cid, conv.rid, conv.rcid), AccountID: id}, nil
		}
	}

	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.AutoDeleteConversation = true
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	neon := Models["gemini-4-neon"]
	setThinkingWire(&neon, thinkingExtended)
	tinyPNG := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

	// Turn 1: 纯文本
	h := []map[string]any{{"role": "user", "content": "u1"}}
	a1, _, _, err := callGeminiConv(h, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("turn 1 failed: %v", err)
	}
	// Turn 2: 带截图
	h = append(h,
		map[string]any{"role": "assistant", "content": a1},
		map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "check screenshot"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": tinyPNG}},
		}},
	)
	a2, _, _, err := callGeminiConv(h, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("turn 2 (image) failed: %v", err)
	}

	// Turn 3 首次请求：撞 inner[31] 返回错误
	h3 := append(append([]map[string]any{}, h...),
		map[string]any{"role": "assistant", "content": a2},
		map[string]any{"role": "user", "content": "follow up after image"},
	)
	if _, _, _, err := callGeminiConv(h3, neon, nil, nil, nil, nil); err == nil {
		t.Fatal("expected turn 3 attempt 1 to return errUpstreamFailureReply")
	}

	delMu.Lock()
	gotDel := append([]string(nil), deletedCIDs...)
	delMu.Unlock()
	if len(gotDel) != 0 {
		t.Fatalf("post-upstream failure must NOT auto-delete parent cid with committed history, deleted=%v", gotDel)
	}

	// Turn 3 重试：必须命中 r_2 归档锚点，且不再重传 Turn 2 图片（pending=0）
	a3, _, _, err := callGeminiConv(h3, neon, nil, nil, nil, nil)
	if err != nil || a3 != "ans3_recovered" {
		t.Fatalf("turn 3 retry failed: a3=%q err=%v", a3, err)
	}
	if branchRID != "r_2" {
		t.Fatalf("retry should branch from post-image anchor r_2, got %q", branchRID)
	}
	if len(seenPendingLens) != 4 || seenPendingLens[1] != 1 || seenPendingLens[3] != 0 {
		t.Fatalf("expected image uploaded only on turn 2 (not re-uploaded on turn 3 retry), pendingLens=%v", seenPendingLens)
	}
}

// TestTaskModelVariantsUseTaskSessionIgnoreThinkingTiersAndSwitchCleanlyWithChat 验证：
//  1. gemini-4-neon-task / gemini-4-hydrogen-task / gemini-4-carbon-task 需登录、优雅忽略三协议思考调档、
//     在 /v1beta/models 中报告 thinking=true；
//  2. 普通 Chat 模型（inner[49]=nil）与 -task 模型（inner[49]=40）在同一对话历史中互切时：
//     - Chat -> Task 冻结 Chat 锚点并新建 Task Session（不走会失忆的 KDNZr），后续 Task 轮次原地增量续接；
//     - Task -> Chat 冻结 Task 锚点并新建 Chat Session；
//     - 回退到早先冻结的 Chat 锚点仍可走 KDNZr 分支。
func TestTaskModelVariantsUseTaskSessionIgnoreThinkingTiersAndSwitchCleanlyWithChat(t *testing.T) {
	resetConversationTestState(t)
	id := addTestAccount(t, "task-model-variants-acct")
	acct := accountByID(id)
	xsrfMu.Lock()
	xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "tmv-xsrf", fetched: time.Now()}
	xsrfMu.Unlock()
	t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

	// 1. 校验三款 -task 模型解析、思考调档忽略、登录要求与 /v1beta/models thinking 标记
	for _, name := range []string{"gemini-4-neon-task", "gemini-4-hydrogen-task", "gemini-4-carbon-task"} {
		_, mc, err := resolveModel(name)
		if err != nil {
			t.Fatalf("resolveModel(%q) failed: %v", name, err)
		}
		if !mc.TaskSession || !modelNeedsLogin(mc) || supportsThinkingTiers(mc) {
			t.Fatalf("%s flags mismatch: %+v", name, mc)
		}
		applyOpenAIThinkingOption(&mc, map[string]interface{}{"reasoning_effort": "high"})
		applyAnthropicThinkingOption(&mc, json.RawMessage(`{"type":"enabled","budget_tokens":16000}`), nil)
		b := 16000
		applyGeminiThinkingOption(&mc, "HIGH", &b)
		if mc.thinkWire() != thinkingNormal {
			t.Fatalf("%s must ignore thinking-tier params and stay wire=1, got %d", name, mc.thinkWire())
		}
		info := geminiModelInfo(name, mc)
		if info["thinking"] != true {
			t.Fatalf("geminiModelInfo(%q) must report thinking=true, got %+v", name, info)
		}
	}

	// 2. Chat <-> Task 互切与原地续接
	type rec struct {
		cid    string
		slot49 any
		prompt string
	}
	var recs []rec
	branchCalls := 0
	chatSeq, taskSeq := 0, 0
	withUploadTransport(t, func(r *http.Request) (*http.Response, error) {
		rawBody, _ := io.ReadAll(r.Body)
		vals, _ := url.ParseQuery(string(rawBody))
		var respBody string
		switch r.URL.Query().Get("rpcids") {
		case branchConversationRPC:
			branchCalls++
			meta := make([]any, 18)
			meta[0] = "c_chat_branch_1"
			meta[16] = []any{"r_cb_1", "c_chat_1", "r_1"}
			respBody = conversationTestRPC(t, branchConversationRPC, []any{meta})
		case "hNvQHb":
			row := []any{[]any{"c_chat_branch_1", "r_cb_1"}, nil, nil, []any{[]any{[]any{"rc_cb_1"}}, nil, nil, "rc_cb_1"}}
			respBody = conversationTestRPC(t, "hNvQHb", []any{[]any{row}})
		default:
			var outer, inner []any
			_ = json.Unmarshal([]byte(vals.Get("f.req")), &outer)
			_ = json.Unmarshal([]byte(outer[1].(string)), &inner)
			ids := inner[2].([]any)
			cid := ids[0].(string)
			isTask := inner[49] == float64(40)
			if cid == "" {
				if isTask {
					taskSeq++
					cid = fmt.Sprintf("c_task_%d", taskSeq)
				} else {
					chatSeq++
					cid = fmt.Sprintf("c_chat_%d", chatSeq)
				}
			}
			recs = append(recs, rec{cid: cid, slot49: inner[49], prompt: inner[0].([]any)[0].(string)})
			rid := fmt.Sprintf("r_%d", len(recs))
			respBody = conversationTestRawWithIDs(t, fmt.Sprintf("ans_%d", len(recs)), cid, rid, "rc_"+rid)
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(respBody)), Request: r}, nil
	})
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AnonFirst = false
	rtVal.RetryAttempts = 1
	rtMu.Unlock()

	msg := func(role, text string) map[string]any { return map[string]any{"role": role, "content": text} }
	neonChat := Models["gemini-4-neon"]
	setThinkingWire(&neonChat, thinkingMedium)
	neonTask := Models["gemini-4-neon-task"]

	ask := func(mc ModelConfig, hist []map[string]any) (string, *StreamResult) {
		t.Helper()
		txt, _, res, err := callGeminiConv(hist, mc, nil, nil, nil, nil)
		if err != nil {
			t.Fatalf("callGeminiConv failed: %v", err)
		}
		return txt, res
	}

	// Turn 1: Chat (c_chat_1, slot49=nil, res.TaskSession=false)
	h := []map[string]any{msg("user", "u1")}
	a1, r1 := ask(neonChat, h)
	if r1.TaskSession {
		t.Fatal("chat model must set StreamResult.TaskSession=false")
	}
	hAfterT1 := append(append([]map[string]any{}, h...), msg("assistant", a1))

	// Turn 2: 切到 gemini-4-neon-task -> 冻结 c_chat_1 并新建 c_task_1（slot49=40，不走 KDNZr）
	h = append(append([]map[string]any{}, hAfterT1...), msg("user", "u2_task"))
	a2, r2 := ask(neonTask, h)
	if !r2.TaskSession {
		t.Fatal("task model must set StreamResult.TaskSession=true")
	}

	// Turn 3: 继续 gemini-4-neon-task -> 直接原地续接 c_task_1（仅发增量 u3_task）
	h = append(h, msg("assistant", a2), msg("user", "u3_task"))
	a3, r3 := ask(neonTask, h)
	if !r3.TaskSession {
		t.Fatal("task continuation must keep StreamResult.TaskSession=true")
	}

	// Turn 4: 切回 gemini-4-neon (Chat) -> 冻结 c_task_1 并新建 c_chat_2（不从 Task 做 KDNZr 分支）
	h = append(h, msg("assistant", a3), msg("user", "u4_chat"))
	_, r4 := ask(neonChat, h)
	if r4.TaskSession {
		t.Fatal("switching back to chat model must set StreamResult.TaskSession=false")
	}

	// Turn 5: rewind 到 Turn 1 的 Chat 锚点并用 gemini-4-neon -> 命中 c_chat_1 走 KDNZr 分支
	hRW := append(append([]map[string]any{}, hAfterT1...), msg("user", "u5_rw_chat"))
	_, _ = ask(neonChat, hRW)

	if branchCalls != 1 {
		t.Fatalf("expected exactly 1 KDNZr branch (only for Chat rewind), got %d", branchCalls)
	}
	wantCIDs := []string{"c_chat_1", "c_task_1", "c_task_1", "c_chat_2", "c_chat_branch_1"}
	want49 := []any{nil, float64(40), float64(40), nil, nil}
	if len(recs) != len(wantCIDs) {
		t.Fatalf("expected %d requests, got %d: %+v", len(wantCIDs), len(recs), recs)
	}
	for i := range wantCIDs {
		if recs[i].cid != wantCIDs[i] || recs[i].slot49 != want49[i] {
			t.Errorf("turn %d: got cid=%q slot49=%v, want cid=%q slot49=%v", i+1, recs[i].cid, recs[i].slot49, wantCIDs[i], want49[i])
		}
	}
	if strings.Contains(recs[2].prompt, "u1") || !strings.Contains(recs[2].prompt, "u3_task") {
		t.Fatalf("task turn 3 should send incremental delta only, got %q", recs[2].prompt)
	}
}
