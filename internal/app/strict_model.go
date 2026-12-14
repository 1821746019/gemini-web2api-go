package app

import (
	"errors"
	"fmt"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	strictModeOff    = "off"
	strictModeAuto   = "auto"
	strictModeStrict = "strict"

	// 新会话在调度选中的号上遇到降级时，若该号缓存未确认耗尽，同号最多重试 2 次以过滤 Google 偶发路由抖动。
	maxSameAccountDowngradeRetries = 2
	// 经 jSf9Qc 实测确认仍有充足余量（偶发抖动）时的短退避时长，避免误锁好号 5 小时。
	downgradeJitterCooldown = 2 * time.Minute
	// 同一账号同一模型在该窗口内再次降级，即认定为连续降级（不再按偶发抖动放行）。
	recentDowngradeWindow = 10 * time.Minute
)

// effectiveStrictModelMode 返回当前生效的严格模型模式（off / auto / strict），向下兼容旧布尔 strict_model。
func effectiveStrictModelMode(c RuntimeConfig) string {
	switch c.StrictModelMode {
	case strictModeAuto:
		return strictModeAuto
	case strictModeStrict:
		return strictModeStrict
	case strictModeOff:
		return strictModeOff
	default:
		if c.StrictModel {
			return strictModeStrict
		}
		return strictModeOff
	}
}

// normalizeStrictModelConfig 同步 StrictModelMode 与遗留布尔字段 StrictModel。
// 面板 PUT 传回明确的 strict_model_mode 时以它为准并回写 StrictModel。
func normalizeStrictModelConfig(c *RuntimeConfig) {
	if c == nil {
		return
	}
	switch c.StrictModelMode {
	case strictModeOff:
		c.StrictModel = false
	case strictModeAuto, strictModeStrict:
		c.StrictModel = true
	case "":
		if c.StrictModel {
			c.StrictModelMode = strictModeStrict
		} else {
			c.StrictModelMode = strictModeOff
		}
	}
}

// ModelDowngradedError 表示 strict_model 开着时上游把请求静默降级了。
// 它不是上游故障：同一个号重试只会再降级一次（除非明确判定为新会话偶发抖动），所以重试循环见到它直接停。
type ModelDowngradedError struct {
	Requested string // 请求模型的显示名（ModelConfig.Upstream）
	Reported  string // 服务端自报实际用的
	AccountID int64  // 被降级的号，0 = 匿名
	// RetryAfter 是全池都在冷却时最早那个号解冻还要多久，0 = 不知道。
	RetryAfter time.Duration
}

func (e *ModelDowngradedError) Error() string {
	if e.Reported == "" {
		return fmt.Sprintf("every cookie account was recently downgraded on %s "+
			"(quota exhausted; strict_model is on), retry after %s", e.Requested, e.RetryAfter.Round(time.Second))
	}
	return fmt.Sprintf("requested %s but upstream answered with %s "+
		"(account quota for this model is likely exhausted; strict_model is on)", e.Requested, e.Reported)
}

// 被降级的号按（账号, 模型）冷却：额度按档位算，Argon 用完了 Flash 照样能用，
// 所以不能把整个号停掉。只放内存——重启后每个号最多再被降级一次就重新记上。
type downgradeKey struct {
	accountID int64
	model     string // ModelConfig.Upstream
}

var (
	downgradeMu       sync.Mutex
	downgradeUntil    = map[downgradeKey]time.Time{}
	recentDowngradeAt = map[downgradeKey]time.Time{}
)

// quotaResetFn 查账号额度用完后的重置时间，便于测试替换。
var quotaResetFn = accountQuotaReset

// 冷却到重置时间之后再多等一会，免得刚好卡在重置那一秒又被降级。
const quotaResetMargin = time.Minute

func noteRecentDowngrade(accountID int64, model string) {
	if accountID <= 0 || model == "" {
		return
	}
	downgradeMu.Lock()
	recentDowngradeAt[downgradeKey{accountID, model}] = time.Now()
	downgradeMu.Unlock()
}

func hasRecentDowngrade(accountID int64, model string) bool {
	if accountID <= 0 || model == "" {
		return false
	}
	now := time.Now()
	downgradeMu.Lock()
	defer downgradeMu.Unlock()
	key := downgradeKey{accountID, model}
	ts, ok := recentDowngradeAt[key]
	if !ok {
		return false
	}
	if now.Sub(ts) > recentDowngradeWindow {
		delete(recentDowngradeAt, key)
		return false
	}
	return true
}

func clearRecentDowngrade(accountID int64, model string) {
	if accountID <= 0 || model == "" {
		return
	}
	downgradeMu.Lock()
	delete(recentDowngradeAt, downgradeKey{accountID, model})
	downgradeMu.Unlock()
}

func clearAccountDowngrades(accountID int64) {
	if accountID <= 0 {
		return
	}
	downgradeMu.Lock()
	for k := range downgradeUntil {
		if k.accountID == accountID {
			delete(downgradeUntil, k)
		}
	}
	for k := range recentDowngradeAt {
		if k.accountID == accountID {
			delete(recentDowngradeAt, k)
		}
	}
	downgradeMu.Unlock()
}

// latestAccountCooldownUntil 返回指定账号当前最晚的未过期冷却结束时间（unix 秒），0 表示无冷却。
func latestAccountCooldownUntil(accountID int64) int64 {
	if accountID <= 0 {
		return 0
	}
	now := time.Now()
	var latest time.Time
	downgradeMu.Lock()
	for k, until := range downgradeUntil {
		if !until.After(now) {
			delete(downgradeUntil, k)
			continue
		}
		if k.accountID == accountID && until.After(latest) {
			latest = until
		}
	}
	downgradeMu.Unlock()
	if tu := accountThrottleUntil(accountID, now); tu.After(latest) {
		latest = tu
	}
	if latest.IsZero() {
		return 0
	}
	return latest.Unix()
}

// markDowngraded 先按 strict_model_cooldown_min 冷却，再异步查一次用量（jSf9Qc）：
//   - 有额度桶用完：改为冷却到它的重置时间 + 1 分钟；
//   - 付费号（tier > 1）实测 5h 与周桶都仍有充足余量：判为 Google 偶发路由抖动，缩短冷却至 2 分钟，避免误锁好号 5 小时；
//   - 免费号请求付费档或查不到用量：维持固定值。
func markDowngraded(accountID int64, mc ModelConfig) {
	mins := rtCfg().StrictModelCooldownMin
	if accountID == 0 || mins <= 0 {
		return
	}
	key := downgradeKey{accountID, mc.Upstream}
	now := time.Now()
	fixed := now.Add(time.Duration(mins) * time.Minute)
	downgradeMu.Lock()
	downgradeUntil[key] = fixed
	recentDowngradeAt[key] = now
	downgradeMu.Unlock()

	go func() {
		queryAt := time.Now()
		reset, ok := quotaResetFn(accountID)
		if ok {
			until := reset.Add(quotaResetMargin)
			downgradeMu.Lock()
			// 查的这段时间里又被标过一次（或被清掉）就不覆盖，以新的为准。
			if cur, exists := downgradeUntil[key]; exists && cur.Equal(fixed) {
				downgradeUntil[key] = until
			}
			downgradeMu.Unlock()
			logf("[strict_model] 账号 #%d 额度已用完，%s 冷却到 %s", accountID, mc.Upstream, until.Format(time.RFC3339))
			return
		}
		// 若刚拉回的新鲜快照确认是付费号且余量仍充足，说明是偶发抖动，缩短冷却避免误锁 5 小时。
		snap := getAccountQuotaSnapshot(accountID)
		if snap == nil || snap.Tier <= 1 || snap.FetchedAt < queryAt.Unix()-5 {
			return
		}
		minCheck := rtCfg().StrictModelMinQuotaPct
		if minCheck < 5 {
			minCheck = 5
		}
		if !snap.hasSufficientQuotaAt(time.Now(), minCheck) {
			return
		}
		shortUntil := time.Now().Add(downgradeJitterCooldown)
		if shortUntil.After(fixed) {
			return
		}
		downgradeMu.Lock()
		if cur, exists := downgradeUntil[key]; exists && cur.Equal(fixed) {
			downgradeUntil[key] = shortUntil
		}
		downgradeMu.Unlock()
		_, _, ratio5h, _, _ := snap.effectiveFiveHour(time.Now())
		logf("[strict_model] 账号 #%d 实测仍有余量（5h 剩 %.0f%%），%s 判为偶发抖动、冷却缩短至 %s",
			accountID, ratio5h*100, mc.Upstream, downgradeJitterCooldown)
	}()
}

func isAccountCoolingForModel(accountID int64, mc ModelConfig) bool {
	if accountID <= 0 || mc.Upstream == "" {
		return false
	}
	now := time.Now()
	downgradeMu.Lock()
	defer downgradeMu.Unlock()
	key := downgradeKey{accountID, mc.Upstream}
	until, ok := downgradeUntil[key]
	if !ok {
		return false
	}
	if !until.After(now) {
		delete(downgradeUntil, key)
		return false
	}
	return true
}

// coolingAccounts 返回正在为 mc 冷却的号，以及其中最早那个还要多久解冻。顺手清掉过期项。
func coolingAccounts(mc ModelConfig) (map[int64]bool, time.Duration) {
	out := map[int64]bool{}
	var soonest time.Duration
	now := time.Now()
	downgradeMu.Lock()
	defer downgradeMu.Unlock()
	for k, until := range downgradeUntil {
		left := until.Sub(now)
		if left <= 0 {
			delete(downgradeUntil, k)
			continue
		}
		if k.model != mc.Upstream {
			continue
		}
		out[k.accountID] = true
		if soonest == 0 || left < soonest {
			soonest = left
		}
	}
	return out, soonest
}

// hasSufficientAlternateAccount 判断池里是否还有除 currentID 以外、未排除、未冷却且剩余额度充足的健康备号。
func hasSufficientAlternateAccount(mc ModelConfig, currentID int64, exclude map[int64]bool) bool {
	cooling, _ := coolingAccounts(mc)
	minPct := rtCfg().StrictModelMinQuotaPct
	for _, a := range accountList() {
		if a.Status != "enabled" || a.FailCount > 0 {
			continue
		}
		if a.ID == currentID || exclude[a.ID] || cooling[a.ID] {
			continue
		}
		if accountHasSufficientQuota(a.ID, minPct) {
			return true
		}
	}
	return false
}

func hasEnabledAccountExcept(skip map[int64]bool) bool {
	for _, a := range accountList() {
		if a.Status == "enabled" && !skip[a.ID] {
			return true
		}
	}
	return false
}

// modelSkipAccounts 为直接指定账号（如同号重试）构建兜底换号时的跳过集合，
// 与 pickAccountForModel 保持一致：strict 模式始终排除冷却号；auto 模式在存在非冷却备号时排除冷却号。
func modelSkipAccounts(mc ModelConfig, exclude map[int64]bool, currentID int64) map[int64]bool {
	base := map[int64]bool{}
	for id := range exclude {
		base[id] = true
	}
	mode := effectiveStrictModelMode(rtCfg())
	if mode == strictModeOff || mc.Upstream == "" {
		return base
	}
	merged := map[int64]bool{}
	for id := range base {
		merged[id] = true
	}
	cooling, _ := coolingAccounts(mc)
	for id := range cooling {
		merged[id] = true
	}
	if mode == strictModeAuto && len(merged) > len(base) {
		probe := map[int64]bool{}
		for id := range merged {
			probe[id] = true
		}
		if currentID > 0 {
			probe[currentID] = true
		}
		if !hasEnabledAccountExcept(probe) {
			return base
		}
	}
	return merged
}

// pickAccountForModel 挑号，跳过 exclude（本次请求里已经被降级过的）和正在为 mc 冷却的号。
// 返回的 skip 是两者合集，换号重取时要接着用它。
//
//   - strict 模式：池里有号但全被跳过时报 *ModelDowngradedError（429），绝不退回匿名或放行降级；
//   - auto 模式：避开冷却号挑不到时（全池已耗尽/冷却），只要还有未在本次 exclude 里的启用号，
//     放行一个启用号继续跑（后续由 strictLineCheck 放行降级响应，不报 429 打断任务）。
func pickAccountForModel(mc ModelConfig, exclude map[int64]bool) (*CookieAccount, map[int64]bool, error) {
	skip := map[int64]bool{}
	for id := range exclude {
		skip[id] = true
	}
	mode := effectiveStrictModelMode(rtCfg())
	var soonest time.Duration
	if mode != strictModeOff && mc.Upstream != "" {
		var cooling map[int64]bool
		cooling, soonest = coolingAccounts(mc)
		for id := range cooling {
			skip[id] = true
		}
	}
	if a, ok := pickCookieAccountExcept(skip); ok {
		return a, skip, nil
	}
	if mode == strictModeAuto && len(skip) > len(exclude) {
		if a, ok := pickCookieAccountExcept(exclude); ok {
			return a, exclude, nil
		}
	}
	if len(skip) > 0 && hasCookie() {
		return nil, skip, &ModelDowngradedError{Requested: mc.Upstream, RetryAfter: soonest}
	}
	return nil, skip, nil
}

// retryOnAnotherAccount 判断一次降级要不要换号重来，要的话先把这个号记进冷却和 exclude。
// 匿名降级没号可换；已经吐过内容的不能重来（客户端会收到两遍）。
func retryOnAnotherAccount(res *StreamResult, err error, mc ModelConfig, exclude map[int64]bool) bool {
	var mde *ModelDowngradedError
	if !errors.As(err, &mde) || mde.AccountID == 0 {
		return false
	}
	markDowngraded(mde.AccountID, mc)
	exclude[mde.AccountID] = true
	logf("[strict_model] 账号 #%d 在 %s 上被降级成 %s", mde.AccountID, mc.Upstream, mde.Reported)
	return res == nil || (res.Emitted == "" && res.EmittedReasoning == "")
}

// writeModelDowngraded 回 429 insufficient_quota：跟 OpenAI 额度用完同一个形状，
// agent 客户端本来就会把它当「换号 / 等一会」处理，而不是当成功。
func writeModelDowngraded(w http.ResponseWriter, e *ModelDowngradedError) {
	if e.RetryAfter > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(e.RetryAfter.Seconds()))))
	}
	writeJSON(w, 429, map[string]interface{}{"error": map[string]string{
		"message": e.Error(),
		"type":    "insufficient_quota",
		"code":    "model_downgraded",
	}})
}

// strictLineCheck 返回新会话默认上下文的逐行降级检查函数（保持旧签名兼容）。
func strictLineCheck(mc ModelConfig, accountID func() int64) func(line string) error {
	return strictLineCheckForRequest(mc, accountID, false, nil, 0)
}

// strictLineCheckForRequest 返回逐行检查降级的函数；开关关着或模型没登记 Upstream 时返回 nil。
// 每行先过它再转发正文：显示名跟第一段正文在同一行或更早出现，先查再发即可在吐出第一个字前决定掐断或放行。
//
// auto 模式下在掐断前先确认是否有可切换的充足备号（或同号重试余量）：
//   - 新会话：若当前号未确认耗尽且仍有同号重试次数，先掐断同号重试；否则仅当池里有充足备号才掐断切换，
//     全池见底时直接放行降级响应，零浪费、不报 429；
//   - 续接会话：若原号余量充足且为首次偶发抖动，直接放行本轮保住长会话热缓存并异步核查额度；
//     若原号已见底或连续降级且池里有充足备号，则掐断交由上层无感迁移重建。
func strictLineCheckForRequest(mc ModelConfig, accountID func() int64, isContinuation bool,
	exclude map[int64]bool, sameAcctRetriesLeft int) func(line string) error {
	mode := effectiveStrictModelMode(rtCfg())
	if mode == strictModeOff || mc.Upstream == "" {
		return nil
	}
	decidedPass := false
	return func(line string) error {
		if decidedPass {
			return nil
		}
		name := extractUpstreamModel(line)
		if name == "" {
			return nil
		}
		aid := accountID()
		if !modelDowngraded(mc, name) {
			if aid > 0 {
				clearRecentDowngrade(aid, mc.Upstream)
			}
			return nil
		}
		if mode == strictModeStrict {
			return &ModelDowngradedError{Requested: mc.Upstream, Reported: name, AccountID: aid}
		}
		// auto 模式
		if aid <= 0 {
			decidedPass = true
			return nil
		}
		if isContinuation {
			minPct := rtCfg().StrictModelMinQuotaPct
			low := accountQuotaKnownLowOrExhausted(aid, minPct)
			consec := hasRecentDowngrade(aid, mc.Upstream)
			if !low && !consec {
				decidedPass = true
				noteRecentDowngrade(aid, mc.Upstream)
				refreshAccountQuotaAsync(aid, true)
				logf("[strict_model] 账号 #%d 续接偶发降级成 %s（缓存余量仍足），放行本轮保护热缓存并核查额度", aid, name)
				return nil
			}
			if hasSufficientAlternateAccount(mc, aid, exclude) {
				return &ModelDowngradedError{Requested: mc.Upstream, Reported: name, AccountID: aid}
			}
			decidedPass = true
			noteRecentDowngrade(aid, mc.Upstream)
			refreshAccountQuotaAsync(aid, false)
			logf("[strict_model] 账号 #%d 续接降级成 %s，但池内无余量 ≥%d%% 的备号，放行降级响应", aid, name, minPct)
			return nil
		}
		// 新会话（auto 模式）
		if sameAcctRetriesLeft > 0 && !accountQuotaKnownExhausted(aid) {
			return &ModelDowngradedError{Requested: mc.Upstream, Reported: name, AccountID: aid}
		}
		if hasSufficientAlternateAccount(mc, aid, exclude) {
			return &ModelDowngradedError{Requested: mc.Upstream, Reported: name, AccountID: aid}
		}
		decidedPass = true
		noteRecentDowngrade(aid, mc.Upstream)
		refreshAccountQuotaAsync(aid, false)
		logf("[strict_model] 账号 #%d 降级成 %s，但池内无余量 ≥%d%% 的备号，放行降级响应", aid, name, rtCfg().StrictModelMinQuotaPct)
		return nil
	}
}

// modelNameFoldRe 把字母数字和点以外的东西都折成空格：连字符、全角后缀（"扩展"）
// 一并抹掉，"3.5 Flash-Lite" 和 "3.5 flash lite" 才比得上。
var modelNameFoldRe = regexp.MustCompile(`[^a-z0-9.]+`)

func foldModelName(s string) string {
	return strings.TrimSpace(modelNameFoldRe.ReplaceAllString(strings.ToLower(s), " "))
}

// modelDowngraded 判断服务端自报的显示名是不是请求的那个模型。
//
// 按「整词前缀」比：思考档会在名字后面挂后缀（"3.1 Pro High"、"3.6 Flash 扩展"），
// 后缀改过名（扩展 → High），所以只认前缀；但必须断在词边界，否则 "3.5 Flash" 会
// 把 "3.5 Flash-Lite" 当成自己。
//
// 看不见就不判：没自报（reported 为空）或模型没登记 Upstream 一律当没降级——
// 误报会让开了开关的人白白丢请求，比漏判更伤。
// 已确认的原地改名可由 UpstreamAliases 放行（旧 Flash → Hydrogen）；显式 Hydrogen
// 条目没有旧名别名，因此返回 3.8 Flash 时仍会报降级。
func modelDowngraded(mc ModelConfig, reported string) bool {
	want := foldModelName(mc.Upstream)
	got := foldModelName(reported)
	if want == "" || got == "" {
		return false
	}
	// 上游切到了生图 / 音乐后端：不是额度降级，换号只会重复生成（#105）
	if reportedMediaTool(reported) != 0 {
		return false
	}
	if got == want || strings.HasPrefix(got, want+" ") {
		return false
	}
	for _, alias := range mc.UpstreamAliases {
		if name := foldModelName(alias); name != "" && (got == name || strings.HasPrefix(got, name+" ")) {
			return false
		}
	}
	return true
}
