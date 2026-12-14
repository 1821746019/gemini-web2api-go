package app

import (
	"fmt"
	"math"
	"sync"
	"time"
)

// QuotaBucket 表示 jSf9Qc 返回的单个额度窗口（window=1 为 5 小时窗，window=2 为周窗）。
type QuotaBucket struct {
	Window    int     `json:"window"`
	Remaining float64 `json:"remaining"`
	Full      float64 `json:"full"`
	UsedRatio float64 `json:"used_ratio"`
	ResetAt   int64   `json:"reset_at"` // unix 秒
}

// AccountQuotaSnapshot 是单个账号最近一次从 jSf9Qc 拉取到的额度快照。
type AccountQuotaSnapshot struct {
	AccountID  int64        `json:"account_id"`
	Tier       int          `json:"tier"` // 1=Free, 2=Pro, 6=Ultra...
	FiveHour   *QuotaBucket `json:"five_hour"`
	Weekly     *QuotaBucket `json:"weekly"`
	FetchedAt  int64        `json:"fetched_at"`
	PendingEst float64      `json:"-"` // 上次实测后在内存里乐观预扣的估算 credits
	LastError  string       `json:"last_error,omitempty"`
}

// AccountQuotaView 是面板 API 返回的脱敏额度展示结构。
type AccountQuotaView struct {
	Tier         int              `json:"tier"`
	TierLabel    string           `json:"tier_label"`
	FiveHour     *QuotaBucketView `json:"five_hour,omitempty"`
	Weekly       *QuotaBucketView `json:"weekly,omitempty"`
	FetchedAt    int64            `json:"fetched_at"`
	CoolingUntil int64            `json:"cooling_until,omitempty"`
	LastError    string           `json:"last_error,omitempty"`
}

// QuotaBucketView 是单个额度桶给面板展示的精简字段。
type QuotaBucketView struct {
	Remaining    int64 `json:"remaining"`
	Full         int64 `json:"full"`
	RemainingPct int   `json:"remaining_pct"`
	ResetAt      int64 `json:"reset_at"`
}

const (
	quotaRefreshInterval     = 5 * time.Minute
	quotaActiveLookback      = 15 * time.Minute
	quotaMinFetchGap         = 45 * time.Second
	quotaBootWarmupDelay     = 10 * time.Second
	quotaSweepTickInterval   = 2 * time.Minute
	quotaOptimisticNewConv   = 10.0
	quotaOptimisticContTurn  = 8.0
	quotaWeeklyLowRatio      = 0.05
	quotaScheduleBandRatio   = 0.15
	quotaExhaustedUsedCutoff = 0.99
)

type quotaInflightCall struct {
	done chan struct{}
	snap *AccountQuotaSnapshot
	err  error
}

var (
	accountQuotaMu       sync.RWMutex
	accountQuotaCache    = map[int64]*AccountQuotaSnapshot{}
	accountQuotaInflight = map[int64]*quotaInflightCall{}
	// fetchAccountQuotaFn 供单测替换，避免触发外网请求。
	fetchAccountQuotaFn = fetchAccountQuotaFromUpstream
)

// parseUsageSnapshot 从 jSf9Qc 原始响应中解析档位及 5 小时 / 周额度桶。
func parseUsageSnapshot(accountID int64, body string, now time.Time) (*AccountQuotaSnapshot, error) {
	for _, p := range wrbPayloads(body) {
		if len(p) < 2 {
			continue
		}
		tierF, _ := p[0].(float64)
		buckets, _ := p[1].([]any)
		snap := &AccountQuotaSnapshot{
			AccountID: accountID,
			Tier:      int(tierF),
			FetchedAt: now.Unix(),
		}
		for _, it := range buckets {
			b, _ := it.([]any)
			if len(b) < 4 {
				continue
			}
			rem, _ := b[0].(float64) // JSPB 对 0 常省成 null，零值即 0
			used, _ := b[1].(float64)
			winF, _ := b[2].(float64)
			win := int(winF)
			var full float64
			if len(b) > 6 {
				full, _ = b[6].(float64)
			}
			var resetAt int64
			if ts, _ := b[3].([]any); len(ts) > 0 {
				if pair, _ := ts[0].([]any); len(pair) > 0 {
					if sec, _ := pair[0].(float64); sec > 0 {
						resetAt = int64(sec)
					}
				}
			}
			if full > 0 && rem > full {
				rem = full
			}
			if rem < 0 {
				rem = 0
			}
			if used <= 0 && full > 0 && rem < full {
				used = 1 - rem/full
			}
			qb := &QuotaBucket{
				Window:    win,
				Remaining: rem,
				Full:      full,
				UsedRatio: used,
				ResetAt:   resetAt,
			}
			switch win {
			case 1:
				snap.FiveHour = qb
			case 2:
				snap.Weekly = qb
			}
		}
		if snap.Tier > 0 || snap.FiveHour != nil || snap.Weekly != nil {
			return snap, nil
		}
	}
	return nil, fmt.Errorf("jSf9Qc: no quota payload in response")
}

func cloneQuotaBucket(b *QuotaBucket) *QuotaBucket {
	if b == nil {
		return nil
	}
	cp := *b
	return &cp
}

func cloneQuotaSnapshot(s *AccountQuotaSnapshot) *AccountQuotaSnapshot {
	if s == nil {
		return nil
	}
	cp := *s
	cp.FiveHour = cloneQuotaBucket(s.FiveHour)
	cp.Weekly = cloneQuotaBucket(s.Weekly)
	return &cp
}

// bucketEffectiveState 计算单个桶在 now 时刻的有效剩余量、满额和剩余比例。
// 已跨过 ResetAt 但缓存尚未刷新时，视为桶已恢复满额（避免把刚重置的号继续当空桶）。
func bucketEffectiveState(b *QuotaBucket, pendingEst float64, now time.Time) (rem, full, remRatio float64, exhausted, ok bool) {
	if b == nil {
		return 0, 0, 0, false, false
	}
	if b.ResetAt > 0 && now.Unix() >= b.ResetAt {
		if b.Full > 0 {
			return b.Full, b.Full, 1.0, false, true
		}
		return 1, 1, 1.0, false, true
	}
	if b.Full > 0 {
		rem = b.Remaining - pendingEst
		if rem < 0 {
			rem = 0
		}
		remRatio = rem / b.Full
		used := 1 - remRatio
		if b.Remaining <= 0 || b.UsedRatio >= quotaExhaustedUsedCutoff || rem <= 0 || used >= quotaExhaustedUsedCutoff {
			exhausted = true
		}
		return rem, b.Full, remRatio, exhausted, true
	}
	// 无满额字段时退回 used_ratio 判定
	remRatio = 1 - b.UsedRatio
	if remRatio < 0 {
		remRatio = 0
	}
	exhausted = b.Remaining <= 0 && b.UsedRatio >= quotaExhaustedUsedCutoff
	return b.Remaining, 0, remRatio, exhausted, true
}

func (s *AccountQuotaSnapshot) effectiveFiveHour(now time.Time) (rem, full, remRatio float64, exhausted, ok bool) {
	if s == nil {
		return 0, 0, 0, false, false
	}
	return bucketEffectiveState(s.FiveHour, s.PendingEst, now)
}

func (s *AccountQuotaSnapshot) effectiveWeekly(now time.Time) (rem, full, remRatio float64, exhausted, ok bool) {
	if s == nil {
		return 0, 0, 0, false, false
	}
	return bucketEffectiveState(s.Weekly, s.PendingEst, now)
}

func (s *AccountQuotaSnapshot) isExhaustedAt(now time.Time) bool {
	if s == nil {
		return false
	}
	if _, _, _, exh, ok := s.effectiveFiveHour(now); ok && exh {
		return true
	}
	if _, _, _, exh, ok := s.effectiveWeekly(now); ok && exh {
		return true
	}
	return false
}

// hasSufficientQuotaAt 判断该快照在 now 时刻是否满足「剩余额度充足」（5h >= minPct% 且周桶未耗尽）。
func (s *AccountQuotaSnapshot) hasSufficientQuotaAt(now time.Time, minPct int) bool {
	if s == nil {
		return true // 尚无缓存时默认假设可用，不阻断启动初期流量
	}
	if s.isExhaustedAt(now) {
		return false
	}
	if _, _, wRatio, wExh, wOK := s.effectiveWeekly(now); wOK {
		if wExh || (minPct > 0 && wRatio < 0.01) {
			return false
		}
	}
	if _, _, ratio5h, exh5h, ok5h := s.effectiveFiveHour(now); ok5h {
		if exh5h {
			return false
		}
		if minPct > 0 && ratio5h < float64(minPct)/100.0 {
			return false
		}
	}
	return true
}

func getAccountQuotaSnapshot(accountID int64) *AccountQuotaSnapshot {
	if accountID <= 0 {
		return nil
	}
	accountQuotaMu.RLock()
	cp := cloneQuotaSnapshot(accountQuotaCache[accountID])
	accountQuotaMu.RUnlock()
	return cp
}

func setAccountQuotaSnapshot(snap *AccountQuotaSnapshot) {
	if snap == nil || snap.AccountID <= 0 {
		return
	}
	accountQuotaMu.Lock()
	accountQuotaCache[snap.AccountID] = cloneQuotaSnapshot(snap)
	accountQuotaMu.Unlock()
}

func deleteAccountQuotaSnapshot(accountID int64) {
	if accountID <= 0 {
		return
	}
	accountQuotaMu.Lock()
	delete(accountQuotaCache, accountID)
	delete(accountQuotaInflight, accountID)
	accountQuotaMu.Unlock()
}

func clearAccountQuotaCache() {
	accountQuotaMu.Lock()
	accountQuotaCache = map[int64]*AccountQuotaSnapshot{}
	accountQuotaInflight = map[int64]*quotaInflightCall{}
	accountQuotaMu.Unlock()
}

// noteAccountQuotaSpend 在内存缓存上做轻量乐观预扣，避免 5 分钟缓存窗内多个新会话扎堆同一账号。
// 下次 jSf9Qc 实测写回时会直接覆盖校准，不影响服务端真实计费。
func noteAccountQuotaSpend(accountID int64, credits float64) {
	if accountID <= 0 || credits <= 0 {
		return
	}
	now := time.Now().Unix()
	accountQuotaMu.Lock()
	if snap := accountQuotaCache[accountID]; snap != nil && snap.FiveHour != nil {
		if snap.FiveHour.ResetAt == 0 || now < snap.FiveHour.ResetAt {
			snap.PendingEst += credits
		}
	}
	accountQuotaMu.Unlock()
}

func accountQuotaKnownExhausted(accountID int64) bool {
	snap := getAccountQuotaSnapshot(accountID)
	return snap != nil && snap.isExhaustedAt(time.Now())
}

func accountQuotaKnownLowOrExhausted(accountID int64, minPct int) bool {
	snap := getAccountQuotaSnapshot(accountID)
	if snap == nil {
		return false
	}
	return !snap.hasSufficientQuotaAt(time.Now(), minPct)
}

func accountHasSufficientQuota(accountID int64, minPct int) bool {
	snap := getAccountQuotaSnapshot(accountID)
	if snap == nil {
		return true
	}
	return snap.hasSufficientQuotaAt(time.Now(), minPct)
}

// fetchAccountQuotaFromUpstream 向 Google jSf9Qc 拉取指定账号的最新额度快照并写入缓存。
// 通过 acquireSlot 解析出口，严格遵守代理池与 fallback_direct=false（绝不静默直连暴露本机 IP）。
func fetchAccountQuotaFromUpstream(accountID int64) (*AccountQuotaSnapshot, error) {
	a := accountByID(accountID)
	if a == nil || a.Cookie == "" {
		return nil, fmt.Errorf("account #%d not found", accountID)
	}
	picked, ok, slotErr := acquireSlot(a.ProxyID)
	if !ok {
		return nil, fmt.Errorf("acquireSlot: %w", slotErr)
	}
	defer releaseSlot(picked.ID)
	proxyURL := picked.URL
	xsrf, err := getXSRF(a.Cookie, a.AuthUser, proxyURL)
	if err != nil || xsrf == "" {
		return nil, fmt.Errorf("getXSRF: %w", err)
	}
	body, err := fetchUsage(a.Cookie, extractSAPISID(a.Cookie), xsrf, proxyURL, a.AuthUser)
	if err != nil {
		return nil, err
	}
	snap, err := parseUsageSnapshot(accountID, body, time.Now())
	if err != nil {
		return nil, err
	}
	// 顺便刷新 tierCache，避免主请求路径再打一次 jSf9Qc
	if snap.Tier > 0 {
		key := xsrfKey(a.Cookie, a.AuthUser)
		tierMu.Lock()
		tierCache[key] = tierEntry{tier: snap.Tier, fetched: time.Now(), ttl: tierTTL}
		tierMu.Unlock()
	}
	return snap, nil
}

// refreshAccountQuota 刷新单个账号的额度缓存；force=false 时遵守最小拉取防抖间隔，
// force=true 遇并发 in-flight 时等待该次请求完成并返回最新结果（singleflight）。
func refreshAccountQuota(accountID int64, force bool) (*AccountQuotaSnapshot, error) {
	if accountID <= 0 {
		return nil, fmt.Errorf("invalid account id")
	}
	now := time.Now()
	accountQuotaMu.Lock()
	existing := accountQuotaCache[accountID]
	if !force && existing != nil && existing.FetchedAt > 0 && now.Sub(time.Unix(existing.FetchedAt, 0)) < quotaMinFetchGap {
		cp := cloneQuotaSnapshot(existing)
		accountQuotaMu.Unlock()
		return cp, nil
	}
	if call, busy := accountQuotaInflight[accountID]; busy {
		if !force {
			cp := cloneQuotaSnapshot(existing)
			accountQuotaMu.Unlock()
			return cp, nil
		}
		accountQuotaMu.Unlock()
		<-call.done
		return cloneQuotaSnapshot(call.snap), call.err
	}
	call := &quotaInflightCall{done: make(chan struct{})}
	accountQuotaInflight[accountID] = call
	accountQuotaMu.Unlock()

	defer func() {
		accountQuotaMu.Lock()
		if accountQuotaInflight[accountID] == call {
			delete(accountQuotaInflight, accountID)
		}
		accountQuotaMu.Unlock()
		close(call.done)
	}()

	snap, err := fetchAccountQuotaFn(accountID)
	if err != nil {
		call.err = err
		accountQuotaMu.Lock()
		if cur := accountQuotaCache[accountID]; cur != nil {
			cur.LastError = truncate(err.Error(), 160)
		} else {
			accountQuotaCache[accountID] = &AccountQuotaSnapshot{
				AccountID: accountID,
				FetchedAt: time.Now().Unix(),
				LastError: truncate(err.Error(), 160),
			}
		}
		accountQuotaMu.Unlock()
		return nil, err
	}
	setAccountQuotaSnapshot(snap)
	call.snap = cloneQuotaSnapshot(snap)
	return cloneQuotaSnapshot(snap), nil
}

func refreshAccountQuotaAsync(accountID int64, force bool) {
	if accountID <= 0 {
		return
	}
	go func() {
		_, _ = refreshAccountQuota(accountID, force)
	}()
}

// refreshActiveAccountQuotas 由后台定时器调用：仅刷新刚启动未拉过、近期活跃、或已跨过重置点的启用账号。
func refreshActiveAccountQuotas(forceAll bool) {
	now := time.Now()
	for _, a := range accountList() {
		if a.Status != "enabled" || a.FailCount > 0 {
			continue
		}
		if forceAll {
			_, _ = refreshAccountQuota(a.ID, true)
			continue
		}
		snap := getAccountQuotaSnapshot(a.ID)
		need := false
		switch {
		case snap == nil || (snap.FiveHour == nil && snap.Weekly == nil && now.Sub(time.Unix(snap.FetchedAt, 0)) >= quotaRefreshInterval):
			need = true
		case snap.FiveHour != nil && snap.FiveHour.ResetAt > 0 && now.Unix() >= snap.FiveHour.ResetAt:
			need = true
		case snap.Weekly != nil && snap.Weekly.ResetAt > 0 && now.Unix() >= snap.Weekly.ResetAt:
			need = true
		case a.LastUsedAt > 0 && now.Sub(time.Unix(a.LastUsedAt, 0)) <= quotaActiveLookback &&
			now.Sub(time.Unix(snap.FetchedAt, 0)) >= quotaRefreshInterval:
			need = true
		}
		if need {
			_, _ = refreshAccountQuota(a.ID, false)
		}
	}
}

// refreshAllEnabledAccountQuotas 供面板「刷新额度」按钮手动并发刷新所有启用账号。
func refreshAllEnabledAccountQuotas() map[int64]string {
	errs := map[int64]string{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, a := range accountList() {
		if a.Status != "enabled" {
			continue
		}
		wg.Add(1)
		go func(id int64) {
			defer wg.Done()
			if _, err := refreshAccountQuota(id, true); err != nil {
				mu.Lock()
				errs[id] = err.Error()
				mu.Unlock()
			}
		}(a.ID)
	}
	wg.Wait()
	return errs
}

func quotaTierLabel(tier int) string {
	switch {
	case tier == 1:
		return "Free"
	case tier == 2:
		return "Pro"
	case tier >= 6:
		return "Ultra"
	case tier > 2:
		return fmt.Sprintf("Tier %d", tier)
	default:
		return ""
	}
}

func buildBucketView(b *QuotaBucket, now time.Time) *QuotaBucketView {
	if b == nil {
		return nil
	}
	// UI 展示使用最近一次实测值（若已过重置时间则按已恢复满额展示），避免乐观预扣数字跳动误导用户。
	rem, full, ratio, _, ok := bucketEffectiveState(b, 0, now)
	if !ok {
		return nil
	}
	pct := int(math.Round(ratio * 100))
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	return &QuotaBucketView{
		Remaining:    int64(math.Round(rem)),
		Full:         int64(math.Round(full)),
		RemainingPct: pct,
		ResetAt:      b.ResetAt,
	}
}

// accountQuotaView 返回指定账号的面板展示用额度视图（零网络阻塞，纯读缓存）。
func accountQuotaView(accountID int64) *AccountQuotaView {
	snap := getAccountQuotaSnapshot(accountID)
	coolingUntil := latestAccountCooldownUntil(accountID)
	if snap == nil && coolingUntil == 0 {
		return nil
	}
	now := time.Now()
	v := &AccountQuotaView{
		CoolingUntil: coolingUntil,
	}
	if snap != nil {
		v.Tier = snap.Tier
		v.TierLabel = quotaTierLabel(snap.Tier)
		v.FiveHour = buildBucketView(snap.FiveHour, now)
		v.Weekly = buildBucketView(snap.Weekly, now)
		v.FetchedAt = snap.FetchedAt
		v.LastError = snap.LastError
	}
	return v
}
