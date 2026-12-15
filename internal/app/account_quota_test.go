package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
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
	if dbw != nil {
		_, _ = dbw.Exec(`DELETE FROM conversations`)
	}
}

func resetQuotaAndDowngrades(t *testing.T) {
	t.Helper()
	clearAccountQuotaCache()
	clearAccountThrottles()
	downgradeMu.Lock()
	downgradeUntil = map[downgradeKey]time.Time{}
	recentDowngradeAt = map[downgradeKey]time.Time{}
	downgradeMu.Unlock()
	oldFetch := fetchAccountQuotaFn
	oldReset := quotaResetFn
	t.Cleanup(func() {
		clearAccountQuotaCache()
		clearAccountThrottles()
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
		ThoughtsTokenMultiplier: c.ThoughtsTokenMultiplier, TaskThoughtsTokenMultiplier: c.TaskThoughtsTokenMultiplier, ConvTTLMin: c.ConvTTLMin,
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

func TestMixedTierSchedulingNeverCollapsesToLowAccount(t *testing.T) {
	resetQuotaAndDowngrades(t)
	ultra := addTestAccount(t, "mix_ultra")
	proFull := addTestAccount(t, "mix_pro_full")
	proLow := addTestAccount(t, "mix_pro_low")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()

	// Ultra 50% (6000/12000), Pro 100% (2400/2400), Pro 1% (24/2400, oldest last_used_at).
	// 旧实现把 maxRatio=1.0 与 maxRem=6000 交叉比较会导致所有号被过滤进而退化成选 oldest(1%)；
	// 修复后统一以 credits 绝对余量为标尺，必须稳定选中 Ultra。
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Unix(), ultra)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-5*time.Minute).Unix(), proFull)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, now.Add(-60*time.Minute).Unix(), proLow)
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: ultra, Tier: 6, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 6000, Full: 12000, UsedRatio: 0.50, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 180000, Full: 241920, UsedRatio: 0.25, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: proFull, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2400, Full: 2400, UsedRatio: 0.0, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 48384, Full: 48384, UsedRatio: 0.0, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: proLow, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 24, Full: 2400, UsedRatio: 0.99, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 40000, Full: 48384, UsedRatio: 0.17, ResetAt: resetW},
	})

	picked, ok := pickCookieAccount()
	if !ok || picked.ID != ultra {
		t.Fatalf("expected Ultra (%d), got %+v", ultra, picked)
	}
}

func TestStrictModelOffModeHonoredEvenWhenLegacyBoolTrue(t *testing.T) {
	rc := RuntimeConfig{StrictModel: true, StrictModelMode: strictModeOff}
	if got := effectiveStrictModelMode(rc); got != strictModeOff {
		t.Fatalf("explicit strict_model_mode=off must win over legacy bool, got %q", got)
	}
}

func TestRefreshAccountQuotaForceSingleflightWaitsForInflight(t *testing.T) {
	resetQuotaAndDowngrades(t)
	started := make(chan struct{})
	release := make(chan struct{})
	var calls int32
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) {
		atomic.AddInt32(&calls, 1)
		close(started)
		<-release
		return &AccountQuotaSnapshot{
			AccountID: id, Tier: 2, FetchedAt: time.Now().Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 1999, Full: 2400, UsedRatio: 0.16, ResetAt: time.Now().Add(2 * time.Hour).Unix()},
		}, nil
	}

	errCh := make(chan error, 1)
	go func() {
		_, err := refreshAccountQuota(77, false)
		errCh <- err
	}()
	<-started

	doneForce := make(chan *AccountQuotaSnapshot, 1)
	go func() {
		snap, err := refreshAccountQuota(77, true)
		if err != nil {
			t.Errorf("force singleflight returned error: %v", err)
		}
		doneForce <- snap
	}()
	time.Sleep(20 * time.Millisecond)
	close(release)

	if err := <-errCh; err != nil {
		t.Fatalf("leader refresh failed: %v", err)
	}
	snap := <-doneForce
	if snap == nil || snap.FiveHour == nil || snap.FiveHour.Remaining != 1999 {
		t.Fatalf("force waiter should receive fresh singleflight snapshot, got %+v", snap)
	}
	if atomic.LoadInt32(&calls) != 1 {
		t.Fatalf("expected single upstream call via singleflight, got %d", calls)
	}
}

func TestFetchAccountQuotaRespectsFallbackDirectFalse(t *testing.T) {
	resetQuotaAndDowngrades(t)
	acctID := addTestAccount(t, "quota_proxy_guard")
	withTestProxySlot(t, Proxy{
		ID: 99900977, URL: "http://127.0.0.1:7899", Enabled: true,
		FailCount: proxyFailThreshold, LastUsed: time.Now().Unix(),
	}, nil)
	if _, err := fetchAccountQuotaFromUpstream(acctID); err == nil || !strings.Contains(err.Error(), "acquireSlot") {
		t.Fatalf("expected acquireSlot error when all proxies tripped and fallback_direct=false, got %v", err)
	}
}

func TestAutoModeSkipsSameAccountRetriesWhenAccountAlreadyCooling(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	setStrictModelMode(t, strictModeAuto, 10)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	a1 := addTestAccount(t, "cool_a1")
	a2 := addTestAccount(t, "cool_a2")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2200, Full: 2400, UsedRatio: 0.08, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1500, Full: 2400, UsedRatio: 0.37, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) { return getAccountQuotaSnapshot(id), nil }
	quotaResetFn = func(id int64) (time.Time, bool) { return time.Time{}, false }

	neon := Models["gemini-4-neon"]
	// 把两个号都设为冷却，使 a1 即使被兜底选中也处于冷却态（isAccountCoolingForModel == true）。
	// 此时 reqSameAcctRetriesLeft 应为 0（不浪费 2 次同号重试），并在 a1 再次降级后放行/切号而不死循环。
	downgradeMu.Lock()
	downgradeUntil[downgradeKey{a1, neon.Upstream}] = now.Add(10 * time.Minute)
	downgradeUntil[downgradeKey{a2, neon.Upstream}] = now.Add(10 * time.Minute)
	downgradeMu.Unlock()

	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	var seenRetries []int
	var calls int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		atomic.AddInt32(&calls, 1)
		seenRetries = append(seenRetries, conv.reqSameAcctRetriesLeft)
		raw := makeModelReplyRaw("c_cool", "r_cool", "rc_cool", "hydrogen cooling", "4 Hydrogen")
		check := strictLineCheckForRequest(mc, func() int64 { return conv.accountID }, conv.turn > 0, conv.reqExclude, conv.reqSameAcctRetriesLeft)
		if check != nil {
			if err := check(strings.TrimSpace(raw)); err != nil {
				return &StreamResult{AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, err
			}
		}
		conv.cid, conv.rid, conv.rcid = "c_cool", "r_cool", "rc_cool"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, nil
	}

	text, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "hi cooling"}}, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("expected bounded pass-through when all cooling, got err=%v", err)
	}
	if text != "hydrogen cooling" {
		t.Fatalf("unexpected text=%q", text)
	}
	if len(seenRetries) == 0 || seenRetries[0] != 0 {
		t.Fatalf("cooling account should start with reqSameAcctRetriesLeft=0, got %v", seenRetries)
	}
	if atomic.LoadInt32(&calls) > 2 {
		t.Fatalf("cooling accounts must not burn same-account retries or loop, calls=%d", calls)
	}
}

func TestAccountQuotaConcurrentReadWriteRace(t *testing.T) {
	resetQuotaAndDowngrades(t)
	now := time.Now()
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: 888, Tier: 2, FetchedAt: now.Add(-10 * time.Minute).Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2000, Full: 2400, UsedRatio: 0.16, ResetAt: now.Add(2 * time.Hour).Unix()},
	})
	fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) {
		time.Sleep(1 * time.Millisecond)
		return nil, fmt.Errorf("upstream transient boom")
	}

	var wg sync.WaitGroup
	for g := 0; g < 6; g++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				switch idx % 3 {
				case 0:
					if snap := getAccountQuotaSnapshot(888); snap != nil {
						_ = snap.PendingEst
						_ = snap.LastError
					}
				case 1:
					noteAccountQuotaSpend(888, 1)
				case 2:
					_, _ = refreshAccountQuota(888, i%5 == 0)
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestSaveRuntimeConfigRejectsInvalidStrictModelMode(t *testing.T) {
	cur := rtCfg()
	bad := cur
	bad.StrictModelMode = "bogus"
	if err := saveRuntimeConfig(bad); err == nil {
		t.Fatal("saveRuntimeConfig must reject invalid strict_model_mode instead of silently normalizing it")
	}
	if rtCfg().StrictModelMode != cur.StrictModelMode {
		t.Fatalf("rejected saveRuntimeConfig mutated runtime config: got %q want %q", rtCfg().StrictModelMode, cur.StrictModelMode)
	}
}

func TestModelSkipAccountsExcludesCoolingOnRetryPath(t *testing.T) {
	resetQuotaAndDowngrades(t)
	a1 := addTestAccount(t, "skip_a1")
	a2 := addTestAccount(t, "skip_a2")
	a3 := addTestAccount(t, "skip_a3")
	neon := Models["gemini-4-neon"]

	downgradeMu.Lock()
	downgradeUntil[downgradeKey{a2, neon.Upstream}] = time.Now().Add(10 * time.Minute)
	downgradeMu.Unlock()

	// strict 模式始终把冷却中的 a2 放进 skip
	setStrictModelMode(t, strictModeStrict, 10)
	skipStrict := modelSkipAccounts(neon, map[int64]bool{}, a1)
	if !skipStrict[a2] || skipStrict[a3] {
		t.Fatalf("strict mode must skip cooling a2 (%d) and keep healthy a3 (%d), got %v", a2, a3, skipStrict)
	}

	// auto 模式存在健康备号 a3 时也必须排除冷却号 a2，且只读探针不得污染旁观号 a3 的 last_used_at 和乐观额度
	setStrictModelMode(t, strictModeAuto, 10)
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(123456), a3)
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a3, Tier: 2, FetchedAt: time.Now().Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2000, Full: 2400, UsedRatio: 0.16, ResetAt: time.Now().Add(2 * time.Hour).Unix()},
	})
	skipAuto := modelSkipAccounts(neon, map[int64]bool{}, a1)
	if !skipAuto[a2] || skipAuto[a3] {
		t.Fatalf("auto mode with healthy alternate must skip cooling a2, got %v", skipAuto)
	}
	if a3After := accountByID(a3); a3After == nil || a3After.LastUsedAt != 123456 {
		t.Fatalf("modelSkipAccounts must not mutate bystander last_used_at, got %+v", a3After)
	}
	if snap3 := getAccountQuotaSnapshot(a3); snap3 == nil || snap3.PendingEst != 0 {
		t.Fatalf("modelSkipAccounts must not deduct bystander PendingEst, got %+v", snap3)
	}

	// auto 模式当剩余备号全在冷却时，才退回 exclude 允许兜底
	downgradeMu.Lock()
	downgradeUntil[downgradeKey{a3, neon.Upstream}] = time.Now().Add(10 * time.Minute)
	downgradeMu.Unlock()
	skipAutoAllCooling := modelSkipAccounts(neon, map[int64]bool{}, a1)
	if skipAutoAllCooling[a2] || skipAutoAllCooling[a3] {
		t.Fatalf("auto mode when all alternates cooling should fall back to exclude, got %v", skipAutoAllCooling)
	}
}

func TestEmptyContentFrameFailoverFreshAndContinuation(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	if code := extractBardErrorCode(rejectedRaw); code != "1096" {
		t.Fatalf("extractBardErrorCode(rejectedRaw) = %q, want 1096", code)
	}

	a1 := addTestAccount(t, "empty_a1")
	a2 := addTestAccount(t, "empty_a2")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()
	// a1 额度更高，调度先挑 a1
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2200, Full: 2400, UsedRatio: 0.08, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1500, Full: 2400, UsedRatio: 0.37, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})

	oldRun := runConversationTurn
	t.Cleanup(func() { runConversationTurn = oldRun })
	neon := Models["gemini-4-neon"]

	// 1. 新会话首轮在 a1 收到 215B 空内容帧 → 同一请求内自动切到 a2 成功返回 200
	var a1Tries, a2Tries int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if conv.accountID == a1 {
			atomic.AddInt32(&a1Tries, 1)
			return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1096", Turn: conv.turn}
		}
		atomic.AddInt32(&a2Tries, 1)
		raw := makeModelReplyRaw("c_ok_a2", "r_ok_a2", "rc_ok_a2", "recovered on a2", "4 Neon")
		conv.cid, conv.rid, conv.rcid = "c_ok_a2", "r_ok_a2", "rc_ok_a2"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: a2, UpstreamModel: "4 Neon"}, nil
	}

	text, _, res, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "fresh failover"}}, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("fresh emptyContentFrameError should failover to a2, got err=%v", err)
	}
	if text != "recovered on a2" || res.AccountID != a2 || atomic.LoadInt32(&a1Tries) != 1 || atomic.LoadInt32(&a2Tries) != 1 {
		t.Fatalf("unexpected fresh failover result: text=%q acct=%d a1=%d a2=%d", text, res.AccountID, a1Tries, a2Tries)
	}

	// 2. 续接轮次在 a1 收到 215B 空内容帧 → 自动迁移到 a2 重发全量历史成功返回 200
	clearConvStore()
	atomic.StoreInt32(&a1Tries, 0)
	atomic.StoreInt32(&a2Tries, 0)
	scope := convScopeKey(neon, nil, nil, "")
	turn0 := []map[string]interface{}{
		{"role": "user", "content": "hi turn0"},
		{"role": "assistant", "content": "hello turn0"},
	}
	keys0 := convPrefixKeysWithTools(turn0, scope, false, nil)
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_old_a1", rid: "r_old_a1", rcid: "rc_old_a1", turn: 1,
		cookie: "SAPISID=empty_a1; SID=x", sapisid: "empty_a1", isLogin: true, accountID: a1,
	})
	turn1 := append(append([]map[string]interface{}{}, turn0...), map[string]interface{}{"role": "user", "content": "follow up"})
	text2, _, res2, err2 := callGeminiConv(turn1, neon, nil, nil, nil, nil)
	if err2 != nil {
		t.Fatalf("continuation emptyContentFrameError should migrate to a2, got err=%v", err2)
	}
	if text2 != "recovered on a2" || res2.AccountID != a2 || atomic.LoadInt32(&a1Tries) != 1 || atomic.LoadInt32(&a2Tries) != 1 {
		t.Fatalf("unexpected continuation failover result: text=%q acct=%d a1=%d a2=%d", text2, res2.AccountID, a1Tries, a2Tries)
	}

	// 3. code=1095 明确报限流文案 + 挂 2 分钟短冷却，后续新会话自动跳过被限流的 a1 优先选 a2
	e1095 := &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: 2}
	if !strings.Contains(e1095.Error(), "BAS_THROTTLE_OVER_LIMIT") {
		t.Fatalf("code=1095 error message should explain throttle, got %q", e1095.Error())
	}
	clearConvStore()
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if conv.accountID == a1 {
			return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: conv.turn}
		}
		raw := makeModelReplyRaw("c_1095_a2", "r_1095_a2", "rc_1095_a2", "ok after 1095", "4 Neon")
		conv.cid, conv.rid, conv.rcid = "c_1095_a2", "r_1095_a2", "rc_1095_a2"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: a2, UpstreamModel: "4 Neon"}, nil
	}
	if _, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "hit 1095"}}, neon, nil, nil, nil, nil); err != nil {
		t.Fatalf("1095 failover failed: %v", err)
	}
	if until := latestAccountCooldownUntil(a1); until <= time.Now().Unix() {
		t.Fatalf("a1 should enter short cooldown after code=1095, got cooling_until=%d", until)
	}
	// 虽然 a1 5h 余量仍高于 a2，但冷却期内下一次调度必须直接挑 a2
	picked, ok := pickCookieAccount()
	if !ok || picked.ID != a2 {
		t.Fatalf("throttled a1 should be skipped in favor of a2 (%d), got %+v", a2, picked)
	}
}

func TestThrottle1095TieredBackoffAndEscalatingCooldown(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	oldSleep := throttleSleepFn
	oldRand := throttleJitterRand
	oldRun := runConversationTurn
	t.Cleanup(func() {
		throttleSleepFn = oldSleep
		throttleJitterRand = oldRand
		runConversationTurn = oldRun
	})
	// 固定 jitter 中值 0.5 → 因子 1.0，便于精确断言退避序列
	throttleJitterRand = func() float64 { return 0.5 }

	// 验证 ±25% jitter 边界
	throttleJitterRand = func() float64 { return 0.0 }
	if d := jitteredThrottleWait(10 * time.Second); d != 7500*time.Millisecond {
		t.Fatalf("min jitter expected 7.5s, got %s", d)
	}
	throttleJitterRand = func() float64 { return 0.999999 }
	if d := jitteredThrottleWait(10 * time.Second); d < 12490*time.Millisecond || d > 12500*time.Millisecond {
		t.Fatalf("max jitter expected ~12.5s, got %s", d)
	}
	throttleJitterRand = func() float64 { return 0.5 }

	// 1. 阶梯冷却 2m -> 4m -> 8m -> 8m，成功后立即清零回 2m
	if d := markAccountThrottled(501); d != 2*time.Minute {
		t.Fatalf("1st throttle expected 2m, got %s", d)
	}
	if d := markAccountThrottled(501); d != 4*time.Minute {
		t.Fatalf("2nd throttle expected 4m, got %s", d)
	}
	if d := markAccountThrottled(501); d != 8*time.Minute {
		t.Fatalf("3rd throttle expected 8m, got %s", d)
	}
	if d := markAccountThrottled(501); d != 8*time.Minute {
		t.Fatalf("4th throttle should cap at 8m, got %s", d)
	}
	noteAccountThrottleRecovered(501)
	if !accountThrottleUntil(501, time.Now()).IsZero() {
		t.Fatal("noteAccountThrottleRecovered should clear throttle cooldown")
	}
	if d := markAccountThrottled(501); d != 2*time.Minute {
		t.Fatalf("after recovery expected 2m again, got %s", d)
	}
	clearAccountThrottles()

	a1 := addTestAccount(t, "t1095_a1")
	a2 := addTestAccount(t, "t1095_a2")
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 2200, Full: 2400, UsedRatio: 0.08, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	setAccountQuotaSnapshot(&AccountQuotaSnapshot{
		AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
		FiveHour: &QuotaBucket{Window: 1, Remaining: 1500, Full: 2400, UsedRatio: 0.37, ResetAt: reset5h},
		Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
	})
	neon := Models["gemini-4-neon"]
	scope := convScopeKey(neon, nil, nil, "")

	var sleeps []time.Duration
	throttleSleepFn = func(ctx context.Context, d time.Duration) bool {
		if ctx != nil && ctx.Err() != nil {
			return false
		}
		sleeps = append(sleeps, d)
		return true
	}

	// 2. 重上下文热续接（usedContextFile=true）在 a1 上先等 10s、再等 20s，第 2 次重试恢复 → 保住热缓存不换号
	turn0 := []map[string]interface{}{
		{"role": "user", "content": "heavy turn 0"},
		{"role": "assistant", "content": "reply 0"},
	}
	keys0 := convPrefixKeysWithTools(turn0, scope, false, nil)
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_heavy_a1", rid: "r_0", rcid: "rc_0", turn: 1, usedContextFile: true,
		cookie: "SAPISID=t1095_a1; SID=x", sapisid: "t1095_a1", isLogin: true, accountID: a1,
	})
	var a1Calls, a2Calls int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if conv.accountID == a1 {
			n := atomic.AddInt32(&a1Calls, 1)
			if n <= 2 {
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw(conv.cid, "r_1", "rc_1", "saved hot cache", "4 Neon")
			conv.rid, conv.rcid = "r_1", "rc_1"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: a1, UpstreamModel: "4 Neon"}, nil
		}
		atomic.AddInt32(&a2Calls, 1)
		return &StreamResult{AccountID: a2}, fmt.Errorf("should not migrate when hot cache recovered")
	}
	turn1 := append(append([]map[string]interface{}{}, turn0...), map[string]interface{}{"role": "user", "content": "heavy turn 1"})
	text, _, res, err := callGeminiConv(turn1, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("heavy continuation should recover after 10s+20s backoff, got err=%v", err)
	}
	if text != "saved hot cache" || res.AccountID != a1 || atomic.LoadInt32(&a1Calls) != 3 || atomic.LoadInt32(&a2Calls) != 0 {
		t.Fatalf("unexpected heavy recovery: text=%q acct=%d a1=%d a2=%d", text, res.AccountID, a1Calls, a2Calls)
	}
	if len(sleeps) != 2 || sleeps[0] != 10*time.Second || sleeps[1] != 20*time.Second {
		t.Fatalf("expected heavy backoff [10s 20s], got %v", sleeps)
	}

	// 3. 轻上下文续接（无 message.txt）有健康备号时只短等 8s 一次，仍 1095 立刻切到 a2
	clearConvStore()
	clearAccountThrottles()
	sleeps = nil
	atomic.StoreInt32(&a1Calls, 0)
	atomic.StoreInt32(&a2Calls, 0)
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_light_a1", rid: "r_0", rcid: "rc_0", turn: 1, usedContextFile: false,
		cookie: "SAPISID=t1095_a1; SID=x", sapisid: "t1095_a1", isLogin: true, accountID: a1,
	})
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		if conv.accountID == a1 {
			atomic.AddInt32(&a1Calls, 1)
			return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: conv.turn}
		}
		atomic.AddInt32(&a2Calls, 1)
		raw := makeModelReplyRaw("c_mig_a2", "r_m", "rc_m", "migrated light", "4 Neon")
		conv.cid, conv.rid, conv.rcid = "c_mig_a2", "r_m", "rc_m"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: a2, UpstreamModel: "4 Neon"}, nil
	}
	text, _, res, err = callGeminiConv(turn1, neon, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("light continuation should migrate to a2 after 1x8s wait, got err=%v", err)
	}
	if text != "migrated light" || res.AccountID != a2 || atomic.LoadInt32(&a1Calls) != 2 || atomic.LoadInt32(&a2Calls) != 1 {
		t.Fatalf("unexpected light migration: text=%q acct=%d a1=%d a2=%d", text, res.AccountID, a1Calls, a2Calls)
	}
	if len(sleeps) != 1 || sleeps[0] != 8*time.Second {
		t.Fatalf("expected light backoff [8s], got %v", sleeps)
	}

	// 4. 新会话首轮有未限流备号时：0 等待直接切到 a2
	clearConvStore()
	clearAccountThrottles()
	sleeps = nil
	atomic.StoreInt32(&a1Calls, 0)
	atomic.StoreInt32(&a2Calls, 0)
	text, _, res, err = callGeminiConv([]map[string]interface{}{{"role": "user", "content": "fresh 1095"}}, neon, nil, nil, nil, nil)
	if err != nil || res.AccountID != a2 || len(sleeps) != 0 {
		t.Fatalf("fresh 1095 with healthy alternate must switch with 0 sleep, got err=%v acct=%d sleeps=%v", err, res.AccountID, sleeps)
	}

	// 5. 全池都在 1095 限流时：释放出口做 10s 池级退避后恢复，而不是直接 502
	clearConvStore()
	clearAccountThrottles()
	sleeps = nil
	var totalCalls int32
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		n := atomic.AddInt32(&totalCalls, 1)
		if n <= 2 {
			// 第 1 轮 a1 撞 1095，立刻切 a2 也撞 1095 → 全池限流进入 10s 池退避
			return &StreamResult{AccountID: conv.accountID}, &emptyContentFrameError{AccountID: conv.accountID, RawLen: 215, Code: "1095", Turn: conv.turn}
		}
		raw := makeModelReplyRaw("c_pool_ok", "r_p", "rc_p", "pool recovered", "4 Neon")
		conv.cid, conv.rid, conv.rcid = "c_pool_ok", "r_p", "rc_p"
		conv.turn++
		return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Neon"}, nil
	}
	text, _, _, err = callGeminiConv([]map[string]interface{}{{"role": "user", "content": "all pool 1095"}}, neon, nil, nil, nil, nil)
	if err != nil || text != "pool recovered" {
		t.Fatalf("all-pool 1095 should recover after pool backoff, got text=%q err=%v", text, err)
	}
	if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
		t.Fatalf("expected single 10s pool backoff, got %v", sleeps)
	}

	// 6. 退避期间客户端取消 ctx → 立即中断并返回 context.Canceled
	clearConvStore()
	clearAccountThrottles()
	ctx, cancel := context.WithCancel(context.Background())
	throttleSleepFn = func(c context.Context, d time.Duration) bool {
		cancel()
		return c == nil || c.Err() == nil
	}
	convPut(keys0[len(keys0)-1], &convState{
		cid: "c_cancel_a1", rid: "r_0", rcid: "rc_0", turn: 1, usedContextFile: true,
		cookie: "SAPISID=t1095_a1; SID=x", sapisid: "t1095_a1", isLogin: true, accountID: a1,
	})
	runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
		conv.preUpstream = true
		return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: conv.turn}
	}
	_, _, _, err = callGeminiConv(turn1, neon, nil, nil, nil, nil, conversationOptions{ctx: ctx})
	if err != context.Canceled {
		t.Fatalf("client cancel during 1095 backoff must return context.Canceled, got %v", err)
	}
	// 因为 conv.preUpstream==true，取消后原热会话应完整恢复在 convStore 中
	convMu.Lock()
	restored := convStore[keys0[len(keys0)-1]]
	convMu.Unlock()
	if restored == nil || restored.archived || restored.cid != "c_cancel_a1" {
		t.Fatalf("canceled 1095 backoff should restore live parent conv, got %+v", restored)
	}
}

func TestThrottle1095Round1RegressionSuite(t *testing.T) {
	resetQuotaAndDowngrades(t)
	clearConvStore()
	t.Cleanup(clearConvStore)
	rtMu.Lock()
	rtVal.MultiTurn = true
	rtVal.AutoDeleteConversation = false
	rtMu.Unlock()

	oldSleep := throttleSleepFn
	oldRand := throttleJitterRand
	oldRun := runConversationTurn
	oldOnce := streamGenerateOnceFn
	oldDoReq := doGeminiRequestFn
	t.Cleanup(func() {
		throttleSleepFn = oldSleep
		throttleJitterRand = oldRand
		runConversationTurn = oldRun
		streamGenerateOnceFn = oldOnce
		doGeminiRequestFn = oldDoReq
	})
	throttleJitterRand = func() float64 { return 0.5 }
	var sleeps []time.Duration
	throttleSleepFn = func(ctx context.Context, d time.Duration) bool {
		if ctx != nil && ctx.Err() != nil {
			return false
		}
		sleeps = append(sleeps, d)
		return true
	}

	neon := Models["gemini-4-neon"]
	now := time.Now()
	reset5h := now.Add(3 * time.Hour).Unix()
	resetW := now.Add(72 * time.Hour).Unix()

	// Regression #1: A1 在 downgradeUntil 冷却中，A2 持续撞 1095：
	// strict 模式下必须在 A2 上完整走完 [10s, 20s] 池级退避，绝不能切去冷却号 A1 或误报 429 ModelDowngradedError；
	// auto 模式下同样不得在池级退避前误切去已降级冷却的 A1。
	t.Run("cooling_alternate_never_causes_false_429_or_downgrade_switch", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		a1 := addTestAccount(t, "r1_cool_a1")
		a2 := addTestAccount(t, "r1_cool_a2")
		downgradeMu.Lock()
		downgradeUntil[downgradeKey{a1, neon.Upstream}] = now.Add(30 * time.Minute)
		downgradeMu.Unlock()

		for _, mode := range []string{strictModeStrict, strictModeAuto} {
			setStrictModelMode(t, mode, 10)
			clearAccountThrottles()
			sleeps = nil
			var a1Hits, a2Hits int32
			runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
				if conv.accountID == a1 {
					atomic.AddInt32(&a1Hits, 1)
				} else if conv.accountID == a2 {
					atomic.AddInt32(&a2Hits, 1)
				}
				return &StreamResult{AccountID: conv.accountID}, &emptyContentFrameError{AccountID: conv.accountID, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			_, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "mode=" + mode}}, neon, nil, nil, nil, nil)
			var mde *ModelDowngradedError
			if errors.As(err, &mde) {
				t.Fatalf("mode=%s must not turn 1095 into false ModelDowngradedError: %v", mode, err)
			}
			var ece *emptyContentFrameError
			if !errors.As(err, &ece) || ece.Code != "1095" {
				t.Fatalf("mode=%s expected emptyContentFrameError 1095, got %v", mode, err)
			}
			if atomic.LoadInt32(&a1Hits) != 0 {
				t.Fatalf("mode=%s must never route to cooling A1, hits=%d", mode, a1Hits)
			}
			if atomic.LoadInt32(&a2Hits) != 3 {
				t.Fatalf("mode=%s expected 3 attempts on A2 (initial + 2 pool backoffs), got %d", mode, a2Hits)
			}
			if len(sleeps) != 2 || sleeps[0] != 10*time.Second || sleeps[1] != 20*time.Second {
				t.Fatalf("mode=%s expected pool backoff [10s 20s], got %v", mode, sleeps)
			}
		}
	})

	// Regression #2: A1 因 XSRF 失效被硬排除后，A2 撞 1095 进入池级退避，退避后绝不可复活已硬排除的 A1。
	t.Run("pool_backoff_never_resurrects_hard_excluded_account", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		setStrictModelMode(t, strictModeOff, 10)
		a1 := addTestAccount(t, "r2_dead_a1")
		a2 := addTestAccount(t, "r2_live_a2")
		setAccountQuotaSnapshot(&AccountQuotaSnapshot{
			AccountID: a1, Tier: 2, FetchedAt: now.Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 2300, Full: 2400, UsedRatio: 0.04, ResetAt: reset5h},
			Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
		})
		setAccountQuotaSnapshot(&AccountQuotaSnapshot{
			AccountID: a2, Tier: 2, FetchedAt: now.Unix(),
			FiveHour: &QuotaBucket{Window: 1, Remaining: 1500, Full: 2400, UsedRatio: 0.37, ResetAt: reset5h},
			Weekly:   &QuotaBucket{Window: 2, Remaining: 45000, Full: 48384, UsedRatio: 0.07, ResetAt: resetW},
		})
		sleeps = nil
		var a1Hits, a2Hits int32
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			if conv.accountID == a1 {
				atomic.AddInt32(&a1Hits, 1)
				return &StreamResult{AccountID: a1}, &convAccountUnusableError{AccountID: a1, Err: errors.New("no SNlM0e")}
			}
			n := atomic.AddInt32(&a2Hits, 1)
			if n == 1 {
				return &StreamResult{AccountID: a2}, &emptyContentFrameError{AccountID: a2, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw("c_r2", "r_r2", "rc_r2", "a2 ok wave2", "4 Neon")
			conv.cid, conv.rid, conv.rcid = "c_r2", "r_r2", "rc_r2"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: a2, UpstreamModel: "4 Neon"}, nil
		}
		text, _, res, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "hard exclude"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "a2 ok wave2" || res.AccountID != a2 {
			t.Fatalf("expected recovery on a2, got text=%q res=%+v err=%v", text, res, err)
		}
		if atomic.LoadInt32(&a1Hits) != 1 {
			t.Fatalf("hard-excluded XSRF-dead A1 must never be resurrected in Wave 2, hits=%d", a1Hits)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("expected single 10s pool backoff, got %v", sleeps)
		}
	})

	// Regression #3: 4 账号池前 3 个账号撞 1095 时必须触达第 4 个健康账号（不被 maxCookieTries=3 截断）；
	// 全 4 个都撞 1095 时必须进入 10s 池级退避并在 Wave 2 恢复。
	t.Run("four_account_pool_reaches_4th_account_and_enters_pool_backoff", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		setStrictModelMode(t, strictModeOff, 10)
		ids := []int64{
			addTestAccount(t, "r3_a1"),
			addTestAccount(t, "r3_a2"),
			addTestAccount(t, "r3_a3"),
			addTestAccount(t, "r3_a4"),
		}
		// 明确按 a1 > a2 > a3 > a4 排序
		for i, id := range ids {
			_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(100+i*10), id)
		}
		sleeps = nil
		seen := map[int64]int{}
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			seen[conv.accountID]++
			if conv.accountID != ids[3] {
				return &StreamResult{AccountID: conv.accountID}, &emptyContentFrameError{AccountID: conv.accountID, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw("c_a4", "r_a4", "rc_a4", "fourth account ok", "4 Neon")
			conv.cid, conv.rid, conv.rcid = "c_a4", "r_a4", "rc_a4"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Neon"}, nil
		}
		text, _, res, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "reach 4th"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "fourth account ok" || res.AccountID != ids[3] || len(sleeps) != 0 {
			t.Fatalf("expected 4th account to succeed with 0 sleep, got text=%q acct=%d sleeps=%v err=%v seen=%v", text, res.AccountID, sleeps, err, seen)
		}

		// 全 4 个账号在 Wave 1 全撞 1095 -> 必须进入 10s 池退避，而非在 maxCookieTries=3 处退出
		clearConvStore()
		clearAccountThrottles()
		sleeps = nil
		var calls int32
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			n := atomic.AddInt32(&calls, 1)
			if n <= 4 {
				return &StreamResult{AccountID: conv.accountID}, &emptyContentFrameError{AccountID: conv.accountID, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw("c_w2", "r_w2", "rc_w2", "wave2 ok", "4 Neon")
			conv.cid, conv.rid, conv.rcid = "c_w2", "r_w2", "rc_w2"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Neon"}, nil
		}
		text, _, _, err = callGeminiConv([]map[string]interface{}{{"role": "user", "content": "all 4 1095"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "wave2 ok" || len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("all-4 1095 should sleep 10s and recover in Wave 2, got text=%q sleeps=%v calls=%d err=%v", text, sleeps, calls, err)
		}
	})

	// Regression #5: 单账号池归档分支（parent.archived=true）撞 1095 必须退避重建恢复，而不是 0 重试直接 502。
	t.Run("archived_branch_single_account_1095_backs_off_and_recovers", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		setStrictModelMode(t, strictModeOff, 10)
		a1 := addTestAccount(t, "r5_single_arch")
		scope := convScopeKey(neon, nil, nil, "")
		turn0 := []map[string]interface{}{
			{"role": "user", "content": "arch turn 0"},
			{"role": "assistant", "content": "arch reply 0"},
		}
		keys0 := convPrefixKeysWithTools(turn0, scope, false, nil)
		convPut(keys0[len(keys0)-1], &convState{
			cid: "c_arch_a1", rid: "r_0", rcid: "rc_0", turn: 1, archived: true,
			cookie: "SAPISID=r5_single_arch; SID=x", sapisid: "r5_single_arch", isLogin: true, accountID: a1,
		})
		sleeps = nil
		var calls int32
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			n := atomic.AddInt32(&calls, 1)
			if n == 1 {
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw("c_arch_new", "r_1", "rc_1", "archived recovered", "4 Neon")
			conv.cid, conv.rid, conv.rcid = "c_arch_new", "r_1", "rc_1"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: a1, UpstreamModel: "4 Neon"}, nil
		}
		turn1 := append(append([]map[string]interface{}{}, turn0...), map[string]interface{}{"role": "user", "content": "branch follow up"})
		text, _, _, err := callGeminiConv(turn1, neon, nil, nil, nil, nil)
		if err != nil || text != "archived recovered" {
			t.Fatalf("archived branch 1095 on single-account pool must back off and recover, got text=%q err=%v", text, err)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("expected [10s] pool backoff on archived branch, got %v", sleeps)
		}
	})

	// Regression #6: 匿名请求（AccountID==0）在 streamGenerateWithFilesCtx 撞 1095 时必须走退避重试恢复，
	// 且不得被 FallbackAnon=false 误杀成功的匿名重试。
	t.Run("anonymous_streamGenerateWithFilesCtx_1095_backoff_recovers", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		oldFallback := rtCfg().FallbackAnon
		rtMu.Lock()
		rtVal.FallbackAnon = false
		rtMu.Unlock()
		t.Cleanup(func() {
			rtMu.Lock()
			rtVal.FallbackAnon = oldFallback
			rtMu.Unlock()
		})
		sleeps = nil
		var calls int32
		streamGenerateOnceFn = func(ctx context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			n := atomic.AddInt32(&calls, 1)
			if n == 1 {
				return &StreamResult{AccountID: 0}, &emptyContentFrameError{AccountID: 0, RawLen: 215, Code: "1095"}
			}
			return &StreamResult{AccountID: 0, Raw: makeModelReplyRaw("c_anon", "r_anon", "rc_anon", "anon recovered", "3.6 Flash")}, nil
		}
		res, err := streamGenerateWithFilesCtx(context.Background(), "hello anon", "hello anon", Models["gemini-3.6-flash"], nil, nil, nil)
		if err != nil || res == nil || extractResponseText(res.Raw) != "anon recovered" {
			t.Fatalf("anonymous 1095 must back off and recover, got res=%+v err=%v", res, err)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second || atomic.LoadInt32(&calls) != 2 {
			t.Fatalf("expected 1x10s sleep and 2 calls, got sleeps=%v calls=%d", sleeps, calls)
		}
	})

	// Regression #7: Hermes 后台 sidecar 在 streamGenerateConv 中遇到 1095 必须立刻止损（不连撞 attempts=3），
	// 标记 preUpstream=true、挂账号限流冷却，并保住主会话 c_main 完整留在 convStore 中。
	t.Run("hermes_sidecar_1095_fast_stops_and_preserves_main_session", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		rtMu.Lock()
		rtVal.RetryAttempts = 3
		rtVal.RetryDelaySec = 1
		rtMu.Unlock()

		a1 := addTestAccount(t, "r7_sidecar_a1")
		acct := accountByID(a1)
		if acct == nil {
			t.Fatal("failed to load test account")
		}
		// 预填 XSRF 缓存，避免触发外网 /app
		xsrfMu.Lock()
		xsrfCache[xsrfKey(acct.Cookie, acct.AuthUser)] = xsrfEntry{token: "test_xsrf_token", fetched: time.Now()}
		xsrfMu.Unlock()
		t.Cleanup(func() { invalidateXSRF(acct.Cookie) })

		withTestProxySlot(t, Proxy{ID: 99901095, URL: "http://127.0.0.1:18080", Enabled: true}, func(c *RuntimeConfig) {
			c.RetryAttempts = 3
			c.RetryDelaySec = 1
		})

		scope := convScopeKey(neon, nil, nil, "")
		baseMsgs := []map[string]interface{}{
			{"role": "user", "content": "main user msg"},
			{"role": "assistant", "content": "main assistant reply"},
		}
		baseKeys := convPrefixKeysWithTools(baseMsgs, scope, false, nil)
		baseKey := baseKeys[len(baseKeys)-1]
		convPut(baseKey, &convState{
			cid: "c_main_r7", rid: "r_main_r7", rcid: "rc_main_r7", turn: 2,
			cookie: acct.Cookie, sapisid: extractSAPISID(acct.Cookie), isLogin: true, accountID: a1,
		})

		var reqCount int32
		doGeminiRequestFn = func(ctx context.Context, endpoint, body string, headers map[string]string, proxyURL string,
			onLine func(string) error) (int, []byte, int64, []string, error) {
			atomic.AddInt32(&reqCount, 1)
			raw1095 := `)]}'` + "\n" + `[["wrb.fr",null,null,null,null,[8,null,[["type.googleapis.com/google.internal.labs.tailwind.orchestration.v1.BardErrorInfo",[1095]]]]]]`
			return 200, []byte(raw1095), 5, nil, nil
		}
		runConversationTurn = streamGenerateConv

		sidecarPrompt := hermesSkillReviewPrefix + "\nReview the conversation and decide if any skill should be saved.\nYou can only call skill management tools. Other tools will be denied at runtime — do not attempt them."
		sidecarMsgs := append(append([]map[string]interface{}{}, baseMsgs...), map[string]interface{}{"role": "user", "content": sidecarPrompt})
		sctx, scancel := context.WithCancel(context.Background())
		defer scancel()
		_, _, _, err := callGeminiConv(sidecarMsgs, neon, nil, nil, nil, nil, conversationOptions{ctx: sctx})
		var ece *emptyContentFrameError
		if !errors.As(err, &ece) || ece.Code != "1095" {
			t.Fatalf("expected 1095 error on sidecar, got %v", err)
		}
		if atomic.LoadInt32(&reqCount) != 1 {
			t.Fatalf("sidecar 1095 must fast-stop after 1 attempt without hammering, got %d requests", reqCount)
		}
		if accountThrottleUntil(a1, time.Now()).IsZero() {
			t.Fatal("sidecar 1095 must mark account throttled")
		}
		proxyMu.RLock()
		var proxyFailCount int
		for _, p := range proxyCache {
			if p.ID == 99901095 {
				proxyFailCount = p.FailCount
			}
		}
		proxyMu.RUnlock()
		if proxyFailCount != 0 {
			t.Fatalf("1095 account throttle must not penalize proxy health, got fail_count=%d", proxyFailCount)
		}
		convMu.Lock()
		saved := convStore[baseKey]
		convMu.Unlock()
		if saved == nil || saved.archived || saved.cid != "c_main_r7" {
			t.Fatalf("sidecar 1095 must preserve live c_main in convStore, got %+v", saved)
		}
	})

	// Round-2 Regression #1: 登录重试途中遇客户端 cancel 或 slot 限流（429）不得被匿名降级拦截吞成旧的 1095 错误。
	t.Run("streamGenerateWithFilesCtx_preserves_cancel_and_ratelimit_on_retry", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		a1 := addTestAccount(t, "r2f1_a1")
		a2 := addTestAccount(t, "r2f1_a2")
		sleeps = nil

		// Subcase A: Attempt 2 入口前 ctx 被取消，必须返回 context.Canceled
		ctx, cancel := context.WithCancel(context.Background())
		var calls int32
		streamGenerateOnceFn = func(c context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			if atomic.AddInt32(&calls, 1) == 1 {
				cancel()
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095"}
			}
			return &StreamResult{}, c.Err()
		}
		_, err := streamGenerateWithFilesCtx(ctx, "hi", "hi", neon, nil, nil, nil)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled on retry cancel, got %v", err)
		}

		// Subcase B: Attempt 2 选了 A2 但 acquireSlot 报 RateLimitError（带 AccountID=a2），必须透传 429 而非吞成 1095
		clearAccountThrottles()
		atomic.StoreInt32(&calls, 0)
		streamGenerateOnceFn = func(c context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			if atomic.AddInt32(&calls, 1) == 1 {
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095"}
			}
			return &StreamResult{AccountID: a2}, &RateLimitError{Reason: "concurrent"}
		}
		_, err = streamGenerateWithFilesCtx(context.Background(), "hi", "hi", neon, nil, nil, nil)
		var rle *RateLimitError
		if !errors.As(err, &rle) {
			t.Fatalf("expected RateLimitError on retry slot limit, got %v", err)
		}
	})

	// Round-2 Regression #2: streamGenerateOnceWithRetryCtx 内部跳过的 XSRF 死号通过 FailedAccountIDs 回传外层硬排除，
	// 1095 时不再误复活死号并正确触发 A2 池级退避恢复。
	t.Run("streamGenerateWithFilesCtx_propagates_failed_xsrf_accounts_to_hardExclude", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		setStrictModelMode(t, strictModeOff, 10)
		a1 := addTestAccount(t, "r2f2_dead_a1")
		a2 := addTestAccount(t, "r2f2_live_a2")
		sleeps = nil
		var calls int32
		streamGenerateOnceFn = func(c context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			n := atomic.AddInt32(&calls, 1)
			if n == 1 {
				// 模拟 A1 XSRF 失败被内部跳过后切到 A2，A2 撞 1095
				return &StreamResult{AccountID: a2, FailedAccountIDs: []int64{a1}},
					&emptyContentFrameError{AccountID: a2, RawLen: 215, Code: "1095"}
			}
			if !exclude[a1] {
				t.Fatalf("dead account A1 (%d) must remain in exclude after 1095 pool backoff, exclude=%v", a1, exclude)
			}
			return &StreamResult{AccountID: a2, Raw: makeModelReplyRaw("c_f2", "r_f2", "rc_f2", "a2 wave2 ok", "4 Neon")}, nil
		}
		res, err := streamGenerateWithFilesCtx(context.Background(), "hi", "hi", neon, nil, nil, nil)
		if err != nil || res == nil || extractResponseText(res.Raw) != "a2 wave2 ok" {
			t.Fatalf("expected recovery on A2 after pool backoff, got res=%+v err=%v", res, err)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("expected 1x10s pool backoff instead of resurrecting dead A1, got sleeps=%v", sleeps)
		}
	})

	// Round-2 Regression #3: effectiveCoolingForModel 结合 hardExclude：
	// auto 模式下非冷却号 A1 被硬排除（非 1095 空帧或 XSRF 死号）后，剩余冷却号 A2/A3 必须放开可用。
	t.Run("auto_mode_hardExclude_unmasks_cooling_alternates", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		setStrictModelMode(t, strictModeAuto, 10)
		a1 := addTestAccount(t, "r2f3_a1")
		a2 := addTestAccount(t, "r2f3_a2")
		a3 := addTestAccount(t, "r2f3_a3")
		downgradeMu.Lock()
		downgradeUntil[downgradeKey{a2, neon.Upstream}] = now.Add(30 * time.Minute)
		downgradeUntil[downgradeKey{a3, neon.Upstream}] = now.Add(30 * time.Minute)
		downgradeMu.Unlock()

		// Trace A: A1 收到非 1095 空帧（1096）→ auto 模式必须切到冷却号 A2/A3，不提前 502
		sleeps = nil
		var a1Hits, coolHits int32
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			if conv.accountID == a1 {
				atomic.AddInt32(&a1Hits, 1)
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1096", Turn: conv.turn}
			}
			atomic.AddInt32(&coolHits, 1)
			raw := makeModelReplyRaw("c_cool_ok", "r_c", "rc_c", "auto fallback ok", "4 Hydrogen")
			conv.cid, conv.rid, conv.rcid = "c_cool_ok", "r_c", "rc_c"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: conv.accountID, UpstreamModel: "4 Hydrogen"}, nil
		}
		text, _, _, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "auto non1095"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "auto fallback ok" || atomic.LoadInt32(&a1Hits) != 1 || atomic.LoadInt32(&coolHits) != 1 {
			t.Fatalf("auto mode must failover to cooling alternate on non-1095 empty frame, got text=%q err=%v a1=%d cool=%d", text, err, a1Hits, coolHits)
		}

		// Trace B: A1 XSRF 死号入 hardExclude，A2 撞 1095 → 必须 0s 立刻切到未限流的 A3（不再被死号 A1 遮蔽）
		clearConvStore()
		clearAccountThrottles()
		sleeps = nil
		_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(10), a1)
		_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(20), a2)
		_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(30), a3)
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			switch conv.accountID {
			case a1:
				return &StreamResult{AccountID: a1}, &convAccountUnusableError{AccountID: a1, Err: errors.New("no SNlM0e")}
			case a2:
				return &StreamResult{AccountID: a2}, &emptyContentFrameError{AccountID: a2, RawLen: 215, Code: "1095", Turn: conv.turn}
			default:
				raw := makeModelReplyRaw("c_a3_ok", "r_a3", "rc_a3", "a3 zero wait", "4 Hydrogen")
				conv.cid, conv.rid, conv.rcid = "c_a3_ok", "r_a3", "rc_a3"
				conv.turn++
				return &StreamResult{Raw: raw, AccountID: a3, UpstreamModel: "4 Hydrogen"}, nil
			}
		}
		text, _, res, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "auto xsrf+1095"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "a3 zero wait" || res.AccountID != a3 || len(sleeps) != 0 {
			t.Fatalf("expected 0s failover from A2 to unthrottled A3 after A1 hard-excluded, got text=%q res=%+v sleeps=%v err=%v", text, res, sleeps, err)
		}
	})

	// Round-2 Regression #4: 单账号池 auto 模式在 2 次同号降级重试后进入 pass-through 时撞 1095，
	// 退避后重试不得把 sameLeft 重置回 2 导致误报 429 ModelDowngradedError。
	t.Run("streamGenerateWithFilesCtx_keeps_sameAcctRetries_after_1095_pool_backoff", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		setStrictModelMode(t, strictModeAuto, 10)
		a1 := addTestAccount(t, "r2f4_single_auto")
		fetchAccountQuotaFn = func(id int64) (*AccountQuotaSnapshot, error) { return getAccountQuotaSnapshot(id), nil }
		sleeps = nil
		var calls int32
		streamGenerateOnceFn = func(c context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			n := atomic.AddInt32(&calls, 1)
			effectiveSameLeft := 0
			if sameAcctRetries != nil && !isAccountCoolingForModel(a1, mc) {
				if left := maxSameAccountDowngradeRetries - sameAcctRetries[a1]; left > 0 {
					effectiveSameLeft = left
				}
			}
			if n <= 2 {
				return &StreamResult{AccountID: a1, UpstreamModel: "4 Hydrogen"},
					&ModelDowngradedError{Requested: mc.Upstream, Reported: "4 Hydrogen", AccountID: a1}
			}
			if n == 3 {
				// 第 3 次 pass-through 时撞 1095 → 触发 10s 池退避
				return &StreamResult{AccountID: a1}, &emptyContentFrameError{AccountID: a1, RawLen: 215, Code: "1095"}
			}
			// 第 4 次（退避后）：sameLeft 必须仍为 0，不能被重置成 2！
			if effectiveSameLeft != 0 {
				t.Fatalf("expected effectiveSameLeft=0 after 1095 pool backoff, got %d (sameAcctRetries=%v)", effectiveSameLeft, sameAcctRetries)
			}
			raw := makeModelReplyRaw("c_f4", "r_f4", "rc_f4", "auto passthrough ok", "4 Hydrogen")
			check := strictLineCheckForRequest(mc, func() int64 { return a1 }, false, exclude, effectiveSameLeft)
			if check != nil {
				if cerr := check(strings.TrimSpace(raw)); cerr != nil {
					return &StreamResult{AccountID: a1, UpstreamModel: "4 Hydrogen"}, cerr
				}
			}
			return &StreamResult{AccountID: a1, Raw: raw, UpstreamModel: "4 Hydrogen"}, nil
		}
		res, err := streamGenerateWithFilesCtx(context.Background(), "hi", "hi", neon, nil, nil, nil)
		if err != nil || res == nil || extractResponseText(res.Raw) != "auto passthrough ok" {
			t.Fatalf("expected auto pass-through recovery after 1095 backoff, got res=%+v err=%v", res, err)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second || atomic.LoadInt32(&calls) != 4 {
			t.Fatalf("expected 1x10s sleep and 4 calls, got sleeps=%v calls=%d", sleeps, calls)
		}
	})

	// Round-2 Extra Regression: A2 先撞 1095 切去 A1，结果 A1 是 XSRF 死号 → 必须对 A2 触发 10s 池退避并恢复，
	// 而不是直接用 A1 的 XSRF 错误提前失败（同时覆盖 callGeminiConv 和 streamGenerateWithFilesCtx）。
	t.Run("1095_then_xsrf_dead_alternate_falls_back_to_pool_backoff_on_live_account", func(t *testing.T) {
		resetQuotaAndDowngrades(t)
		clearConvStore()
		setStrictModelMode(t, strictModeOff, 10)
		a1 := addTestAccount(t, "r2ex_dead_a1")
		a2 := addTestAccount(t, "r2ex_live_a2")
		// 让 A2 先被选中
		_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(10), a2)
		_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, int64(20), a1)

		// 1. callGeminiConv 路径
		sleeps = nil
		var a1Hits, a2Hits int32
		runConversationTurn = func(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload, onDelta, onReasoning func(string)) (*StreamResult, error) {
			if conv.accountID == a1 {
				atomic.AddInt32(&a1Hits, 1)
				return &StreamResult{AccountID: a1}, &convAccountUnusableError{AccountID: a1, Err: errors.New("no SNlM0e")}
			}
			if atomic.AddInt32(&a2Hits, 1) == 1 {
				return &StreamResult{AccountID: a2}, &emptyContentFrameError{AccountID: a2, RawLen: 215, Code: "1095", Turn: conv.turn}
			}
			raw := makeModelReplyRaw("c_ex", "r_ex", "rc_ex", "conv recovered a2", "4 Neon")
			conv.cid, conv.rid, conv.rcid = "c_ex", "r_ex", "rc_ex"
			conv.turn++
			return &StreamResult{Raw: raw, AccountID: a2, UpstreamModel: "4 Neon"}, nil
		}
		text, _, res, err := callGeminiConv([]map[string]interface{}{{"role": "user", "content": "1095 then dead"}}, neon, nil, nil, nil, nil)
		if err != nil || text != "conv recovered a2" || res.AccountID != a2 || atomic.LoadInt32(&a1Hits) != 1 || atomic.LoadInt32(&a2Hits) != 2 {
			t.Fatalf("callGeminiConv failed to fall back to A2 pool backoff: text=%q res=%+v err=%v a1=%d a2=%d", text, res, err, a1Hits, a2Hits)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("callGeminiConv expected [10s] backoff, got %v", sleeps)
		}

		// 2. streamGenerateWithFilesCtx 路径
		clearAccountThrottles()
		sleeps = nil
		var calls int32
		streamGenerateOnceFn = func(c context.Context, prompt, latest string, mc ModelConfig, pending []pendingUpload,
			onDelta, onReasoning func(string), exclude map[int64]bool, retryAccountID int64, sameAcctRetries map[int64]int) (*StreamResult, error) {
			switch atomic.AddInt32(&calls, 1) {
			case 1:
				return &StreamResult{AccountID: a2}, &emptyContentFrameError{AccountID: a2, RawLen: 215, Code: "1095"}
			case 2:
				return &StreamResult{AccountID: a1, FailedAccountIDs: []int64{a1}}, errors.New("cookie 池里 1 个账号都不可用")
			default:
				if !exclude[a1] || exclude[a2] {
					t.Fatalf("wave 2 must exclude dead A1 and allow A2, exclude=%v", exclude)
				}
				return &StreamResult{AccountID: a2, Raw: makeModelReplyRaw("c_ex2", "r_ex2", "rc_ex2", "once recovered a2", "4 Neon")}, nil
			}
		}
		res2, err2 := streamGenerateWithFilesCtx(context.Background(), "hi", "hi", neon, nil, nil, nil)
		if err2 != nil || res2 == nil || extractResponseText(res2.Raw) != "once recovered a2" {
			t.Fatalf("streamGenerateWithFilesCtx failed to fall back to A2 pool backoff: res=%+v err=%v", res2, err2)
		}
		if len(sleeps) != 1 || sleeps[0] != 10*time.Second {
			t.Fatalf("streamGenerateWithFilesCtx expected [10s] backoff, got %v", sleeps)
		}
	})
}
