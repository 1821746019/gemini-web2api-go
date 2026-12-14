package app

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func setStrictModelMode(t *testing.T, mode string, minPct int) {
	t.Helper()
	old := rtCfg()
	t.Cleanup(func() {
		rtMu.Lock()
		rtVal = old
		rtMu.Unlock()
	})
	rtMu.Lock()
	rtVal.StrictModelMode = mode
	rtVal.StrictModel = mode != strictModeOff
	rtVal.StrictModelMinQuotaPct = minPct
	rtVal.StrictModelCooldownMin = 300
	rtMu.Unlock()
}

func clearConvStore() {
	convMu.Lock()
	convStore = map[string]*convState{}
	convInFlight = map[string]*convFlight{}
	convMu.Unlock()
}

func resetQuotaAndDowngrades(t *testing.T) {
	t.Helper()
	clearAccountQuotaCache()
	downgradeMu.Lock()
	downgradeUntil = map[downgradeKey]time.Time{}
	recentDowngradeAt = map[downgradeKey]time.Time{}
	downgradeMu.Unlock()
	oldFetch := fetchAccountQuotaFn
	oldReset := quotaResetFn
	t.Cleanup(func() {
		clearAccountQuotaCache()
		downgradeMu.Lock()
		downgradeUntil = map[downgradeKey]time.Time{}
		recentDowngradeAt = map[downgradeKey]time.Time{}
		downgradeMu.Unlock()
		fetchAccountQuotaFn = oldFetch
		quotaResetFn = oldReset
	})
}

func TestParseUsageSnapshotAndEffectiveState(t *testing.T) {
	now := time.Now().Truncate(time.Second)
	reset5h := now.Add(2 * time.Hour).Unix()
	resetW := now.Add(48 * time.Hour).Unix()
	body := fmt.Sprintf(
		`[["wrb.fr","jSf9Qc","[2,[[43206,0.107,2,[[%d,0]],null,null,48384],[1076,0.55,1,[[%d,0]],null,null,2400]],false]",null,null,null,"generic"]]`,
		resetW, reset5h,
	)
	snap, err := parseUsageSnapshot(3, body, now)
	if err != nil {
		t.Fatalf("parseUsageSnapshot failed: %v", err)
	}
	if snap.Tier != 2 || snap.FiveHour == nil || snap.Weekly == nil {
		t.Fatalf("unexpected snapshot: %+v", snap)
	}
	rem, full, ratio, exh, ok := snap.effectiveFiveHour(now)
	if !ok || exh || rem != 1076 || full != 2400 || ratio < 0.44 || ratio > 0.46 {
		t.Fatalf("unexpected 5h state: rem=%v full=%v ratio=%v exh=%v ok=%v", rem, full, ratio, exh, ok)
	}
	// 跨过重置时间后自动视为恢复满额
	remAfter, _, ratioAfter, exhAfter, _ := snap.effectiveFiveHour(time.Unix(reset5h+1, 0))
	if exhAfter || remAfter != 2400 || ratioAfter != 1.0 {
		t.Fatalf("expected full reset after reset_at, got rem=%v ratio=%v exh=%v", remAfter, ratioAfter, exhAfter)
	}
	// 乐观预扣影响调度有效余量，但不污染 UI 实测展示
	resetQuotaAndDowngrades(t)
	setAccountQuotaSnapshot(snap)
	noteAccountQuotaSpend(3, 100)
	afterSpend := getAccountQuotaSnapshot(3)
	remEff, _, _, _, _ := afterSpend.effectiveFiveHour(now)
	if remEff != 976 {
		t.Fatalf("expected optimistic remaining 976, got %v", remEff)
	}
	view := accountQuotaView(3)
	if view == nil || view.FiveHour == nil || view.FiveHour.Remaining != 1076 || view.TierLabel != "Pro" {
		t.Fatalf("unexpected view: %+v", view)
	}
}

func TestPickCookieAccountQuotaAwareScheduling(t *testing.T) {
	resetQuotaAndDowngrades(t)
	a1 := addTestAccount(t, "acct_low")
	a2 := addTestAccount(t, "acct_high")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()

	// a1 更久未用，但 a2 5h 余量高出 45%（远超 15% 容差带）→ 必须选 a2
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-20*time.Minute).Unix(), a1)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-1*time.Minute).Unix(), a2)
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 960, Full: 2400, UsedRatio: 0.60, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2040, Full: 2400, UsedRatio: 0.15, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})
	picked, ok := pickCookieAccount()
	if !ok || picked.ID != a2 {
		t.Fatalf("expected higher-quota a2 (%d), got %+v", a2, picked)
	}

	// 水位接近（差距 < 15%）时，按真实 last_used_at（最久未用优先）轮转
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1700, Full: 2400, UsedRatio: 0.29, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1900, Full: 2400, UsedRatio: 0.21, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-10*time.Minute).Unix(), a1)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-1*time.Minute).Unix(), a2)
	picked, ok = pickCookieAccount()
	if !ok || picked.ID != a1 {
		t.Fatalf("within 15%% band expected older last_used_at a1 (%d), got %+v", a1, picked)
	}
	// 续接更新 last_used_at 后，a2 变成更久未用
	touchAccountLastUsed(a1)
	picked, ok = pickCookieAccount()
	if !ok || picked.ID != a2 {
		t.Fatalf("after touching a1 expected a2 (%d), got %+v", a2, picked)
	}

	// 混档位：Ultra (12000 剩 80% = 9600) vs Pro (2400 剩 85% = 2040)，绝对 credits 差距远超 15%，优先派给 Ultra
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 6, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 9600, Full: 12000, UsedRatio: 0.20, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 200000, Full: 241920, UsedRatio: 0.17, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2040, Full: 2400, UsedRatio: 0.15, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Unix(), a1)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-30*time.Minute).Unix(), a2)
	picked, ok = pickCookieAccount()
	if !ok || picked.ID != a1 {
		t.Fatalf("mixed tier expected Ultra a1 (%d) with 9600 credits over Pro a2, got %+v", a1, picked)
	}
}

func TestMarkDowngradedShortensCooldownOnPaidJitter(t *testing.T) {
	resetQuotaAndDowngrades(t)
	setStrictModelMode(t, strictModeAuto, 10)
	neon := Models["gemini-4-neon"]
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()

	// 付费号（tier=2）查回仍有 45% 余量 → 冷却缩短为 2 分钟
	donePaid := make(chan struct{})
	quotaResetFn = func(id int64) (time.Time, bool) {
		defer close(donePaid)
		setAccountQuotaSnapshot(&AccountQuotaSnapshot{
			AccountID: id, Tier: 2, FetchedAt: time.Now().Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 1080, Full: 2400, UsedRatio: 0.55, ResetAt: reset5h},
			Weekly:   &QuotaBucket{Window: 2, Remaining: 43000, Full: 48384, UsedRatio: 0.11, ResetAt: now.Add(72 * time.Hour).Unix()},
		})
		return time.Time{}, false
	}
	markDowngraded(301, neon)
	<-donePaid
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		downgradeMu.Lock()
		u := downgradeUntil[downgradeKey{301, neon.Upstream}]
		downgradeMu.Unlock()
		if !u.IsZero() && time.Until(u) <= downgradeJitterCooldown+5*time.Second {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	downgradeMu.Lock()
	uPaid := downgradeUntil[downgradeKey{301, neon.Upstream}]
	downgradeMu.Unlock()
	if d := time.Until(uPaid); d <= 0 || d > downgradeJitterCooldown+5*time.Second {
		t.Fatalf("paid account jitter should shorten cooldown to ~%s, got %s", downgradeJitterCooldown, d)
	}

	// 免费号（tier=1）即使有余量也维持 300 分钟固定冷却
	doneFree := make(chan struct{})
	quotaResetFn = func(id int64) (time.Time, bool) {
		defer close(doneFree)
		setAccountQuotaSnapshot(&AccountQuotaSnapshot{
			AccountID: id, Tier: 1, FetchedAt: time.Now().Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 500, Full: 600, UsedRatio: 0.16, ResetAt: reset5h},
		})
		return time.Time{}, false
	}
	markDowngraded(302, neon)
	<-doneFree
	time.Sleep(20 * time.Millisecond)
	downgradeMu.Lock()
	uFree := downgradeUntil[downgradeKey{302, neon.Upstream}]
	downgradeMu.Unlock()
	if d := time.Until(uFree); d < 290*time.Minute {
		t.Fatalf("free account on paid model must keep fixed 300m cooldown, got %s", d)
	}
}

func makeModelReplyRaw(cid, rid, rcid, text, model string) string {
	inner := make([]interface{}, 44)
	inner[1] = []interface{}{cid, rid}
	inner[4] = []interface{}{[]interface{}{rcid, []interface{}{text}, nil, nil, nil, nil, nil, nil, []interface{}{2}, "en"}}
	inner[39], inner[42], inner[43] = hexNeon4, model, true
	body, _ := json.Marshal(inner)
	outer, _ := json.Marshal([]interface{}{[]interface{}{"wrb.fr", nil, string(body)}})
	return string(outer) + "\n"
}

func TestCallGeminiConvAutoModeFreshSameAcctRetryFailoverAndPassThrough(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	setStrictModelMode(t, strictModeAuto, 10)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	a1 := addTestAccount(t, "auto_a1")
	a2 := addTestAccount(t, "auto_a2")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()

	// a1 初始额度高于 a2，调度会先选 a1
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2000, Full: 2400, UsedRatio: 0.17, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1200, Full: 2400, UsedRatio: 0.50, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})

	// 阻止测试期间发出真实 jSf9Qc
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) { return getAccountQuotaSnapshot(id), nil }
	quotaResetFn = func(id int64) (time.Time, bool) { return time.Time{}, false }

	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	neon := Models["gemini-4-neon"]

	// 场景 1：新会话在 a1 上偶发抖动 1 次，同号重试第 1 次成功拿回 4 Neon，不换号
	var a1Calls, a2Calls int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		var raw string
		if conv.accountID == a1 {
			n := atomic.AddInt32(&a1Calls, 1)
			if n == 1 {
				raw = makeModelReplyRaw("c_1", "r_1", "rc_1", "hydrogen reply", "4 Hydrogen")
			} else {
				raw = makeModelReplyRaw("c_2", "r_2", "rc_2", "neon recovered", "4 Neon")
			}
		} else {
			atomic.AddInt32(&a2Calls, 1)
			raw = makeModelReplyRaw("c_3", "r_3", "rc_3", "from a2", "4 Neon")
		}
		check := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0, conv.reqExclude, conv.reqSameAcctRetriesLeft)
		if check != nil {
			// 模拟真实流式响应的多帧 chunk：同一条流连续 3 帧都带 "4 Hydrogen"，
			// 首次决定放行后，本轮后续帧必须锁定放行，绝不能把第 1 帧写下的 recentDowngrade 误判成连续降级。
			line := strings.TrimSpace(raw)
			for frame := 0; frame < 3; frame++ {
				if err := check(line); err != nil {
					return &StreamResult{AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, err
				}
			}
		}
		conv.cid, conv.rid, conv.rcid = "c_2", "r_2", "rc_2"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: extractUpstreamModel(raw)}, nil
	}

	msgs := []map[string]interface{}{{"role": "user", "content": "hi jitter"}}
	text, _, res, err := callGeminiConv(msgs, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected jitter recovery, got err=%v", err)
	}
	if text != "neon recovered" || res.AccountID != a1 || atomic.LoadInt32(&a1Calls) != 2 || atomic.LoadInt32(&a2Calls) != 0 {
		t.Fatalf("expected same-account retry recovery on a1, got text=%q acct=%d a1Calls=%d a2Calls=%d", text, res.AccountID, a1Calls, a2Calls)
	}

	// 场景 2：a1 连续 3 次（首轮 + 2 次同号重试）均返回 4 Hydrogen → 切到充足备号 a2 拿回 4 Neon
	clearConvStore()
	atomic.StoreInt32(&a1Calls, 0)
	atomic.StoreInt32(&a2Calls, 0)
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		var raw string
		if conv.accountID == a1 {
			atomic.AddInt32(&a1Calls, 1)
			raw = makeModelReplyRaw("c_1", "r_1", "rc_1", "hydrogen", "4 Hydrogen")
		} else {
			atomic.AddInt32(&a2Calls, 1)
			raw = makeModelReplyRaw("c_2", "r_2", "rc_2", "neon on a2", "4 Neon")
		}
		check := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0, conv.reqExclude, conv.reqSameAcctRetriesLeft)
		if check != nil {
			// 模拟真实流式响应的多帧 chunk：同一条流连续 3 帧都带 "4 Hydrogen"，
			// 首次决定放行后，本轮后续帧必须锁定放行，绝不能把第 1 帧写下的 recentDowngrade 误判成连续降级。
			line := strings.TrimSpace(raw)
			for frame := 0; frame < 3; frame++ {
				if err := check(line); err != nil {
					return &StreamResult{AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, err
				}
			}
		}
		conv.cid, conv.rid, conv.rcid = "c_2", "r_2", "rc_2"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: extractUpstreamModel(raw)}, nil
	}

	msgs2 := []map[string]interface{}{{"role": "user", "content": "hi failover"}}
	text, _, res, err = callGeminiConv(msgs2, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected failover to a2, got err=%v", err)
	}
	if text != "neon on a2" || res.AccountID != a2 || atomic.LoadInt32(&a1Calls) != 3 || atomic.LoadInt32(&a2Calls) != 1 {
		t.Fatalf("expected 3 tries on a1 then failover to a2, got text=%q acct=%d a1=%d a2=%d", text, res.AccountID, a1Calls, a2Calls)
	}

	// 场景 3：全池都不足阈值（a1 0%, a2 5% < 10%）→ auto 模式不掐断、不报 429，直接放行 4 Hydrogen
	clearConvStore()
	downgradeMu.Lock()
	downgradeUntil = map[downgradeKey]time.Time{}
	recentDowngradeAt = map[downgradeKey]time.Time{}
	downgradeMu.Unlock()
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 0, Full: 2400, UsedRatio: 1.0, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 120, Full: 2400, UsedRatio: 0.95, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	atomic.StoreInt32(&a1Calls, 0)
	atomic.StoreInt32(&a2Calls, 0)
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if conv.accountID == a1 {
			atomic.AddInt32(&a1Calls, 1)
		} else {
			atomic.AddInt32(&a2Calls, 1)
		}
		raw := makeModelReplyRaw("c_pass", "r_pass", "rc_pass", "passed hydrogen", "4 Hydrogen")
		check := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0, conv.reqExclude, conv.reqSameAcctRetriesLeft)
		if check != nil {
			// 模拟真实流式响应的多帧 chunk：同一条流连续 3 帧都带 "4 Hydrogen"，
			// 首次决定放行后，本轮后续帧必须锁定放行，绝不能把第 1 帧写下的 recentDowngrade 误判成连续降级。
			line := strings.TrimSpace(raw)
			for frame := 0; frame < 3; frame++ {
				if err := check(line); err != nil {
					return &StreamResult{AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, err
				}
			}
		}
		conv.cid, conv.rid, conv.rcid = "c_pass", "r_pass", "rc_pass"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, nil
	}
	msgs3 := []map[string]interface{}{{"role": "user", "content": "hi passthrough"}}
	text, _, res, err = callGeminiConv(msgs3, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected auto mode pass-through when pool low, got err=%v", err)
	}
	if text != "passed hydrogen" || res.UpstreamModel != "4 Hydrogen" {
		t.Fatalf("unexpected pass-through result: text=%q model=%q", text, res.UpstreamModel)
	}
}

func TestCallGeminiConvAutoModeContinuationJitterPassAndExhaustedMigrate(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	setStrictModelMode(t, strictModeAuto, 10)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	a1 := addTestAccount(t, "cont_a1")
	a2 := addTestAccount(t, "cont_a2")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()

	// a1 仍有 45%，a2 有 80%
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1080, Full: 2400, UsedRatio: 0.55, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1920, Full: 2400, UsedRatio: 0.20, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) { return getAccountQuotaSnapshot(id), nil }
	quotaResetFn = func(id int64) (time.Time, bool) { return time.Time{}, false }

	neon := Models["gemini-4-neon"]
	scope := convScopeKey(neon, nil, nil, "")
	turn0Msgs := []map[string]interface{}{
		{"role": "user", "content": "turn 0"},
		{"role": "assistant", "content": "reply 0"},
	}
	keys0 := convPrefixKeysWithTools(turn0Msgs, scope, false, nil)
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_0123456789abcdef", rid: "r_0", rcid: "rc_0", turn: 1,
		cookie: "SAPISID=cont_a1; SID=x", sapisid: "cont_a1", isLogin: true, accountID: a1,
	})

	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	var migrated int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		var raw string
		if conv.accountID == a1 {
			raw = makeModelReplyRaw(conv.cid, "r_j", "rc_j", "jitter hydrogen", "4 Hydrogen")
		} else {
			atomic.AddInt32(&migrated, 1)
			raw = makeModelReplyRaw("c_new", "r_new", "rc_new", "migrated neon", "4 Neon")
		}
		check := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0, conv.reqExclude, conv.reqSameAcctRetriesLeft)
		if check != nil {
			// 模拟真实流式响应的多帧 chunk：同一条流连续 3 帧都带 "4 Hydrogen"，
			// 首次决定放行后，本轮后续帧必须锁定放行，绝不能把第 1 帧写下的 recentDowngrade 误判成连续降级。
			line := strings.TrimSpace(raw)
			for frame := 0; frame < 3; frame++ {
				if err := check(line); err != nil {
					return &StreamResult{AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, err
				}
			}
		}
		if conv.cid == "" {
			conv.cid = "c_new"
		}
		conv.rid, conv.rcid = "r_j", "rc_j"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: extractUpstreamModel(raw)}, nil
	}

	// 1. 原号仍有 45% 的首次续接抖动 → 直接放行保住热缓存，不迁移
	turn1Msgs := append(append([]map[string]interface{}{}, turn0Msgs...), map[string]interface{}{"role": "user", "content": "turn 1"})
	text, _, res, err := callGeminiConv(turn1Msgs, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected single jitter pass-through on continuation, got err=%v", err)
	}
	if text != "jitter hydrogen" || res.AccountID != a1 || atomic.LoadInt32(&migrated) != 0 {
		t.Fatalf("expected no migration on single jitter, got text=%q acct=%d migrated=%d", text, res.AccountID, migrated)
	}

	// 2. 下一轮继续在原号降级（连续降级）且 a2 额度充足 → 立刻无感迁移到 a2 重建会话
	turn2Msgs := append(append([]map[string]interface{}{}, turn1Msgs...),
		map[string]interface{}{"role": "assistant", "content": text},
		map[string]interface{}{"role": "user", "content": "turn 2"},
	)
	text, _, res, err = callGeminiConv(turn2Msgs, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected seamless migration to a2 on consecutive downgrade, got err=%v", err)
	}
	if text != "migrated neon" || res.AccountID != a2 || atomic.LoadInt32(&migrated) != 1 {
		t.Fatalf("expected seamless migration to a2, got text=%q acct=%d migrated=%d", text, res.AccountID, migrated)
	}
}

func TestAdminCookieQuotaEndpointAndConfigModeCompat(t *testing.T) {
	resetQuotaAndDowngrades(t)
	a1 := addTestAccount(t, "ui_a1")
	now := time.Now()
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) {
		return &AccountQuotaSnapshot{
			AccountID: id, Tier: 2, FetchedAt: now.Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 1800, Full: 2400, UsedRatio: 0.25, ResetAt: now.Add(2 * time.Hour).Unix()},
			Weekly:   &QuotaBucket{Window: 2, Remaining: 42000, Full: 48384, UsedRatio: 0.13, ResetAt: now.Add(48 * time.Hour).Unix()},
		}, nil
	}

	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/admin/api/cookies/quota", nil)
	handleAdminCookieQuotaRefresh(rec, req)
	if rec.Code != 200 {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var payload struct {
		OK    bool                     `json:"ok"`
		Items []map[string]interface{} `json:"items"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode response failed: %v", err)
	}
	found := false
	for _, it := range payload.Items {
		if int64(it["id"].(float64)) == a1 {
			found = true
			q, ok := it["quota"].(map[string]interface{})
			if !ok || q["tier_label"] != "Pro" {
				t.Fatalf("missing or bad quota view: %#v", it["quota"])
			}
			fh, _ := q["five_hour"].(map[string]interface{})
			if fh == nil || int(fh["remaining_pct"].(float64)) != 75 {
				t.Fatalf("expected 5h remaining_pct=75, got %#v", fh)
			}
		}
	}
	if !found {
		t.Fatalf("account #%d not returned by quota refresh", a1)
	}

	// 验证 strict_model_mode 校验与兼容映射
	c := defaultConfig()
	rc := RuntimeConfig{
		RetryAttempts: c.RetryAttempts, RetryDelaySec: c.RetryDelaySec, RequestTimeout: c.RequestTimeout,
		DefaultModel: c.DefaultModel, PerIPConcurrent: c.PerIPConcurrent, PerIPRPM: c.PerIPRPM, PerIPRPH: c.PerIPRPH,
		RetentionDays: c.RetentionDays, Impersonate: c.Impersonate, GeminiBL: c.GeminiBL,
		ThoughtsTokenMultiplier: c.ThoughtsTokenMultiplier, ConvTTLMin: c.ConvTTLMin,
		StrictModelMode: "auto", StrictModelMinQuotaPct: 10,
	}
	normalizeStrictModelConfig(&rc)
	if !rc.StrictModel || rc.StrictModelMode != strictModeAuto {
		t.Fatalf("auto mode should sync StrictModel=true, got %+v", rc)
	}
	if err := validateRuntimeConfig(rc); err != nil {
		t.Fatalf("valid auto config rejected: %v", err)
	}
	rc.StrictModelMode = "bogus"
	if err := validateRuntimeConfig(rc); err == nil {
		t.Fatal("invalid strict_model_mode should be rejected")
	}
}
