package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	fhttp "github.com/bogdanfinn/fhttp"
)

// 会话保活。同一条 POST /RotateCookies 有两种 payload，刷的不是同一族 cookie：
//
//  1. 哨兵 `[000,"-0000000000000000000"]`：无条件换发 `__Secure-1PSIDTS` /
//     `__Secure-3PSIDTS`。这是登录态真正的短命票（约 30 分钟），不刷就会被
//     当匿名。payload 必须是这串 JSPB（前导零合法、严格 JSON 非法），
//     json.Marshal 会变成 `[0,"…"]`，服务端不认。
//
//  2. 浏览器 iframe 那条：先 GET RotateCookiesPage 拿会话 id，再 POST
//     `[658,"<id>"]`。只刷新 SIDCC / `__Secure-1PSIDCC` / `__Secure-3PSIDCC`，
//     间隔由页面 init(...) 最后一个参数给出（实测 600 秒）。
//
// 以前只做了第 2 条，所以号大概半小时就死（issue #6）。Chrome 新版本还有
// DBSC 设备绑定（GET /RotateBoundCookies + 签名 JWT），那条我们复刻不了；
// 哨兵这条对 Firefox 导出、以及未绑定设备的会话有效。Chrome 导出的号如果
// 反复 401，换 Firefox 重新登录再导出。

const (
	rotatePageURL = "https://accounts.google.com/RotateCookiesPage" +
		"?og_pid=658&rot=3&origin=https%3A%2F%2Fgemini.google.com&exp_id=0"
	rotatePostURL = "https://accounts.google.com/RotateCookies"
	// og_pid 是产品标识，Gemini 固定 658；它既作为上面页面的 query，也回显在页面里。
	rotateProductID = 658
	// 服务端没给出间隔或未配置时的兜底值。
	defaultRotateInterval = 20 * time.Minute
	// 启动后尽快刷一次：导入时 cookie 可能已经快到期，干等 10 分钟会直接过期。
	firstRotateDelay = 15 * time.Second
	// 哨兵 payload。前导零是故意的，见文件头。
	rotate1PSIDTSBody = `[000,"-0000000000000000000"]`
	// 打太勤会 429。Gemini-API / notebooklm-py 都用 60 秒地板。
	min1PSIDTSInterval = 60 * time.Second
)

// 刷新 1PSIDTS 只带这一对。多带实测会 401。
var rotate1PSIDTSCookies = []string{"__Secure-1PSID", "__Secure-1PSIDTS"}

type psidtsAttemptKind int

const (
	psidtsAttemptNone psidtsAttemptKind = iota
	psidtsAttemptOK
	psidtsAttemptOKWithSIDCC
	psidtsAttemptAuthFail
	psidtsAttemptRateLimited
)

var errRotate1PSIDTSAuthCooldown = errors.New("RotateCookies 1PSIDTS 近期鉴权失败（冷却中，跳过重复保活）")

var (
	psidtsMu           sync.Mutex
	psidtsLastAt       = map[int64]time.Time{}
	psidtsLastKind     = map[int64]psidtsAttemptKind{}
	accountRotateMapMu sync.Mutex
	accountRotateMus   = map[int64]*sync.Mutex{}
)

func hasSIDCCCookieName(names []string) bool {
	for _, n := range names {
		if n == "SIDCC" || n == "__Secure-1PSIDCC" || n == "__Secure-3PSIDCC" {
			return true
		}
	}
	return false
}

// resetAccountRotateCooldown clears in-memory 1PSIDTS/SIDCC throttle/outcome state when
// the user replaces, re-enables, or re-syncs an account's cookie.
func resetAccountRotateCooldown(id int64) {
	if id <= 0 {
		return
	}
	psidtsMu.Lock()
	delete(psidtsLastAt, id)
	delete(psidtsLastKind, id)
	psidtsMu.Unlock()
	sidccMu.Lock()
	delete(sidccLastOKAt, id)
	sidccMu.Unlock()
}

func rotateAccountLock(id int64) func() {
	accountRotateMapMu.Lock()
	mu := accountRotateMus[id]
	if mu == nil {
		mu = &sync.Mutex{}
		accountRotateMus[id] = mu
	}
	accountRotateMapMu.Unlock()
	mu.Lock()
	return mu.Unlock
}

// 页面里形如：init('4162200486104360679', 658.0, 0.0, 0.0, 600.0)
// 第一个参数是这个会话的标识，最后一个是下次轮转的间隔秒数。
var rotateInitRe = regexp.MustCompile(`init\('([^']{4,64})'\s*,\s*([0-9.]+)\s*,[^)]*?([0-9.]+)\s*\)`)

// rotateAccount 给一个账号做一次保活：先刷 1PSIDTS，再刷 SIDCC。
// 返回服务端建议的下次间隔，以及这一轮实际刷新的 cookie 名。
func rotateAccount(a CookieAccount) (time.Duration, []string, error) {
	if a.ID > 0 {
		unlock := rotateAccountLock(a.ID)
		defer unlock()
		if fresh := accountByID(a.ID); fresh != nil {
			a = *fresh
		}
	}
	proxyURL := ""
	if a.ProxyID > 0 {
		proxyURL = proxyURLByID(a.ProxyID)
	}

	cookie := a.Cookie
	var names []string
	var psidtsErr, sidccErr error
	interval := configuredRotateInterval()

	c2, n, psidtsKind, err := tryRotate1PSIDTS(a.ID, cookie, proxyURL)
	if err != nil {
		psidtsErr = err
		if !errors.Is(err, errRotate1PSIDTSAuthCooldown) {
			logf("[rotate] 账号 #%d 刷新 1PSIDTS 失败: %v", a.ID, err)
		}
	} else {
		cookie = c2
		names = append(names, n...)
	}

	skipWindow := interval
	if skipWindow < 15*time.Minute {
		skipWindow = 15 * time.Minute
	}
	// 以下情况跳过本次 rotateSIDCC：
	//  - 1PSIDTS 已明确 401/403（或处于 401/403 60s 冷却中），避免重复打 RotateCookiesPage；
	//  - 1PSIDTS 刚返回 429（或处于 429 60s 冷却中），避免继续打同一限流端点；
	//  - 1PSIDTS 本次（或并发调用刚在 60s 内）已顺带刷新 *SIDCC，避免同秒二次 POST 触发 429。
	if psidtsKind == psidtsAttemptAuthFail {
		// Short-circuit: session already rejected by Google auth endpoint.
	} else if psidtsKind == psidtsAttemptRateLimited {
		if psidtsErr == nil {
			sidccErr = fmt.Errorf("RotateCookies 1PSIDTS 近期被限流（冷却中，跳过 SIDCC 轮转）")
		}
	} else if psidtsKind == psidtsAttemptOKWithSIDCC {
		// 1PSIDTS rotation already refreshed *SIDCC; skip redundant SIDCC POST.
	} else if sidccRotatedWithin(a.ID, min1PSIDTSInterval) {
		// 60s 内刚成功轮转过 SIDCC（如并发保活在锁外排队进入），跳过重复 GET+POST 避免 429。
	} else if extensionSyncedWithin(a.ID, skipWindow) {
		// 浏览器扩展近期已推送最新 cookie，由浏览器自身维持 SIDCC，跳过服务端 SIDCC 轮转避免 429。
	} else if left := sidccBackoffLeft(a.ID); left > 0 {
		// 不发请求。记成错误，只在 1PSIDTS 也没刷到时才返回，面板按钮据此不显示「保活成功」。
		sidccErr = fmt.Errorf("SIDCC 保活被限流，%s 后再试", left.Round(time.Second))
	} else {
		c3, iv, n2, err := rotateSIDCC(cookie, proxyURL)
		var rl *rotateRateLimitedError
		switch {
		case errors.As(err, &rl):
			sidccErr = err
			wait := noteSIDCCRateLimited(a.ID, rl.RetryAfter)
			logf("[rotate] 账号 #%d SIDCC 保活被限流（RotateCookies 429），退避 %s 内不再请求",
				a.ID, wait)
		case err != nil:
			sidccErr = err
			logf("[rotate] 账号 #%d SIDCC 保活失败: %v", a.ID, err)
		default:
			noteSIDCCSuccess(a.ID)
			resetSIDCCBackoff(a.ID)
			cookie = c3
			names = append(names, n2...)
			if iv > interval {
				interval = iv
			}
		}
	}

	names = uniqueKeepOrder(names)
	if cookie != a.Cookie {
		old := a.Cookie
		updateAccountCookie(a.ID, cookie)
		invalidateXSRF(old)
	}
	if len(names) > 0 {
		logf("[rotate] 账号 #%d 刷新了 %s", a.ID, strings.Join(names, ", "))
	}
	// 两条路都失败才算失败。1PSIDTS 刷到了但 iframe 页没 init，仍然是续命成功。
	if cookie == a.Cookie && len(names) == 0 {
		if psidtsErr != nil {
			return 0, nil, psidtsErr
		}
		if sidccErr != nil {
			return 0, nil, sidccErr
		}
	}
	noteAccountRotated(a.ID)
	return interval, names, nil
}

// tryRotate1PSIDTS 用哨兵 payload 换发 1PSIDTS。没 __Secure-1PSID 或距上次不足
// 60 秒就跳过；冷却期内沿用上次结果类型，防止并发调用或 401/429 后继续打 rotateSIDCC。
func tryRotate1PSIDTS(id int64, cookie, proxyURL string) (string, []string, psidtsAttemptKind, error) {
	if cookieValue(cookie, "__Secure-1PSID") == "" {
		return cookie, nil, psidtsAttemptNone, nil
	}
	if ok, _ := allow1PSIDTSRotate(id); !ok {
		psidtsMu.Lock()
		lastKind := psidtsLastKind[id]
		psidtsMu.Unlock()
		logf("[rotate] 账号 #%d 跳过 1PSIDTS 刷新（距上次不足 %s，避免 429）", id, min1PSIDTSInterval)
		if lastKind == psidtsAttemptAuthFail {
			return cookie, nil, psidtsAttemptAuthFail, errRotate1PSIDTSAuthCooldown
		}
		return cookie, nil, lastKind, nil
	}
	c2, names, err := rotate1PSIDTS(cookie, proxyURL)
	kind := note1PSIDTSAttemptWithNames(id, names, err)
	if err != nil {
		return cookie, nil, kind, err
	}
	return c2, names, kind, nil
}

func allow1PSIDTSRotate(id int64) (bool, time.Duration) {
	psidtsMu.Lock()
	defer psidtsMu.Unlock()
	last := psidtsLastAt[id]
	if last.IsZero() {
		return true, 0
	}
	elapsed := time.Since(last)
	if elapsed >= min1PSIDTSInterval {
		return true, 0
	}
	return false, min1PSIDTSInterval - elapsed
}

func note1PSIDTSAttempt(id int64, err error) {
	note1PSIDTSAttemptWithNames(id, nil, err)
}

func note1PSIDTSAttemptWithNames(id int64, names []string, err error) psidtsAttemptKind {
	// 成功、401/403、429 都记时间，避免紧接着再打。网络错误不记，允许立刻重试。
	kind := psidtsAttemptOK
	if err != nil {
		msg := err.Error()
		switch {
		case strings.Contains(msg, "HTTP 401"), strings.Contains(msg, "HTTP 403"):
			kind = psidtsAttemptAuthFail
		case strings.Contains(msg, "HTTP 429"):
			kind = psidtsAttemptRateLimited
		default:
			return psidtsAttemptNone
		}
	} else if hasSIDCCCookieName(names) {
		kind = psidtsAttemptOKWithSIDCC
	}
	psidtsMu.Lock()
	psidtsLastAt[id] = time.Now()
	psidtsLastKind[id] = kind
	psidtsMu.Unlock()
	saveRotateState()
	return kind
}

// rotate1PSIDTS POST 哨兵 payload，把响应里的 Set-Cookie 合并回完整 cookie 串。
func rotate1PSIDTS(cookie, proxyURL string) (string, []string, error) {
	subset := cookieSubset(cookie, rotate1PSIDTSCookies)
	headers := map[string]string{
		"Accept":         "*/*",
		"Content-Type":   "application/json",
		"Origin":         "https://accounts.google.com",
		"Cookie":         subset,
		"Cache-Control":  "no-cache",
		"Pragma":         "no-cache",
		"Sec-Fetch-Dest": "empty",
		"Sec-Fetch-Mode": "cors",
		"Sec-Fetch-Site": "same-origin",
	}
	status, setCookie, respBody, err := rotatePost(rotatePostURL, headers, []byte(rotate1PSIDTSBody), proxyURL)
	if err != nil {
		return cookie, nil, err
	}
	if status == 401 || status == 403 {
		return cookie, nil, fmt.Errorf("RotateCookies 1PSIDTS 返回 HTTP %d（Chrome 导出的 cookie 可能受设备绑定限制，建议用 Firefox 重新导出）: %s",
			status, truncate(string(respBody), 120))
	}
	if status != 200 {
		return cookie, nil, fmt.Errorf("RotateCookies 1PSIDTS 返回 HTTP %d: %s", status, truncate(string(respBody), 120))
	}
	merged := mergeSetCookie(cookie, setCookie)
	return merged, setCookieNames(setCookie), nil
}

// rotateSIDCC 走浏览器 iframe 那条：GET 轮转页拿会话 id，再 POST [658, id]。
func rotateSIDCC(cookie, proxyURL string) (string, time.Duration, []string, error) {
	id, interval, pageSet, err := fetchRotateParams(cookie, proxyURL)
	if err != nil {
		return cookie, 0, nil, err
	}
	cookie = mergeSetCookie(cookie, pageSet)

	body := fmt.Sprintf(`[%d,"%s"]`, rotateProductID, id)
	headers := rotatePostHeaders()
	headers["Cookie"] = cookie
	status, setCookie, respBody, err := rotatePost(rotatePostURL, headers, []byte(body), proxyURL)
	if err != nil {
		return cookie, 0, nil, err
	}
	if status == 429 {
		return cookie, 0, nil, &rotateRateLimitedError{RetryAfter: rotateRetryAfter(respBody)}
	}
	if status != 200 {
		return cookie, 0, nil, fmt.Errorf("RotateCookies 返回 HTTP %d: %s", status, truncate(string(respBody), 120))
	}
	cookie = mergeSetCookie(cookie, setCookie)
	names := setCookieNames(append(append([]string{}, pageSet...), setCookie...))
	return cookie, interval, names, nil
}

// rotateRateLimitedError 是 RotateCookies 回 429。实测响应体
// `)]}'\n\n[["identity.hfcr",600],["di",12]]`，600 当作要等的秒数（跟页面给的轮转间隔同值）。
type rotateRateLimitedError struct{ RetryAfter time.Duration }

func (e *rotateRateLimitedError) Error() string {
	return fmt.Sprintf("RotateCookies 返回 HTTP 429（%s 后再试）", e.RetryAfter)
}

var rotateRetryAfterRe = regexp.MustCompile(`"identity\.hfcr"\s*,\s*([0-9]+)`)

// rotateRetryAfter 从 429 响应体里取等待秒数，取不到或越界就用默认轮转间隔。
func rotateRetryAfter(body []byte) time.Duration {
	if m := rotateRetryAfterRe.FindSubmatch(body); m != nil {
		if sec, err := strconv.Atoi(string(m[1])); err == nil && sec >= 60 && sec <= 3600 {
			return time.Duration(sec) * time.Second
		}
	}
	return defaultRotateInterval
}

var sidccBackoffSchedule = []time.Duration{
	10 * time.Minute,
	30 * time.Minute,
	1 * time.Hour,
	2 * time.Hour,
	6 * time.Hour,
}

const rotateStateKVKey = "rotate_state"

type persistedRotateState struct {
	LastRotatedAt   int64 `json:"last_rotated_at,omitempty"`
	PSIDTSLastAt    int64 `json:"psidts_last_at,omitempty"`
	SIDCCResumeAt   int64 `json:"sidcc_resume_at,omitempty"`
	SIDCCFailStreak int   `json:"sidcc_fail_streak,omitempty"`
	ExtSyncLastAt   int64 `json:"ext_sync_last_at,omitempty"`
}

var (
	sidccMu         sync.Mutex
	sidccResumeAt   = map[int64]time.Time{}
	sidccFailStreak = map[int64]int{}
	sidccLastOKAt   = map[int64]time.Time{}
	extSyncMu       sync.Mutex
	extSyncLastAt   = map[int64]time.Time{}
	rotLastMu       sync.Mutex
	rotLastAt       = map[int64]time.Time{}
	rotPersistMu    sync.Mutex
)

func noteSIDCCSuccess(id int64) {
	if id <= 0 {
		return
	}
	sidccMu.Lock()
	sidccLastOKAt[id] = time.Now()
	sidccMu.Unlock()
}

func sidccRotatedWithin(id int64, window time.Duration) bool {
	if id <= 0 || window <= 0 {
		return false
	}
	sidccMu.Lock()
	last := sidccLastOKAt[id]
	sidccMu.Unlock()
	return !last.IsZero() && time.Since(last) < window
}

func noteAccountRotated(id int64) {
	if id <= 0 {
		return
	}
	rotLastMu.Lock()
	rotLastAt[id] = time.Now()
	rotLastMu.Unlock()
	saveRotateState()
}

func accountRotateRemaining(id int64, interval time.Duration) time.Duration {
	if id <= 0 || interval <= 0 {
		return 0
	}
	rotLastMu.Lock()
	last := rotLastAt[id]
	rotLastMu.Unlock()
	if last.IsZero() {
		return 0
	}
	if left := interval - time.Since(last); left > 0 {
		return left
	}
	return 0
}

func saveRotateState() {
	if dbw == nil {
		return
	}
	rotPersistMu.Lock()
	defer rotPersistMu.Unlock()

	now := time.Now()
	state := map[int64]persistedRotateState{}
	merge := func(id int64, fn func(*persistedRotateState)) {
		if id <= 0 {
			return
		}
		s := state[id]
		fn(&s)
		state[id] = s
	}

	rotLastMu.Lock()
	for id, t := range rotLastAt {
		if !t.IsZero() {
			merge(id, func(s *persistedRotateState) { s.LastRotatedAt = t.Unix() })
		}
	}
	rotLastMu.Unlock()

	psidtsMu.Lock()
	for id, t := range psidtsLastAt {
		if !t.IsZero() {
			merge(id, func(s *persistedRotateState) { s.PSIDTSLastAt = t.Unix() })
		}
	}
	psidtsMu.Unlock()

	sidccMu.Lock()
	for id, t := range sidccResumeAt {
		if t.After(now) {
			streak := sidccFailStreak[id]
			merge(id, func(s *persistedRotateState) {
				s.SIDCCResumeAt = t.Unix()
				s.SIDCCFailStreak = streak
			})
		}
	}
	sidccMu.Unlock()

	extSyncMu.Lock()
	for id, t := range extSyncLastAt {
		if !t.IsZero() {
			merge(id, func(s *persistedRotateState) { s.ExtSyncLastAt = t.Unix() })
		}
	}
	extSyncMu.Unlock()

	b, err := json.Marshal(state)
	if err != nil {
		return
	}
	_ = kvSet(rotateStateKVKey, string(b))
}

func loadRotateState() {
	if dbw == nil {
		return
	}
	raw := kvGet(rotateStateKVKey)
	if raw == "" {
		return
	}
	var state map[int64]persistedRotateState
	if err := json.Unmarshal([]byte(raw), &state); err != nil {
		return
	}
	now := time.Now()
	rotLastMu.Lock()
	psidtsMu.Lock()
	sidccMu.Lock()
	extSyncMu.Lock()
	for id, s := range state {
		if id <= 0 {
			continue
		}
		if s.LastRotatedAt > 0 {
			rotLastAt[id] = time.Unix(s.LastRotatedAt, 0)
		}
		if s.PSIDTSLastAt > 0 {
			psidtsLastAt[id] = time.Unix(s.PSIDTSLastAt, 0)
		}
		if s.SIDCCResumeAt > now.Unix() {
			sidccResumeAt[id] = time.Unix(s.SIDCCResumeAt, 0)
			sidccFailStreak[id] = s.SIDCCFailStreak
		}
		if s.ExtSyncLastAt > 0 {
			extSyncLastAt[id] = time.Unix(s.ExtSyncLastAt, 0)
		}
	}
	extSyncMu.Unlock()
	sidccMu.Unlock()
	psidtsMu.Unlock()
	rotLastMu.Unlock()
}

func configuredRotateInterval() time.Duration {
	if m := rtCfg().RotateIntervalMin; m > 0 {
		return time.Duration(m) * time.Minute
	}
	return defaultRotateInterval
}

func noteSIDCCBackoff(id int64, d time.Duration) {
	sidccMu.Lock()
	sidccResumeAt[id] = time.Now().Add(d)
	sidccMu.Unlock()
	saveRotateState()
}

// noteSIDCCRateLimited applies exponential backoff on repeated SIDCC 429s
// (10m -> 30m -> 1h -> 2h -> 6h), respecting any longer server RetryAfter.
func noteSIDCCRateLimited(id int64, serverRetryAfter time.Duration) time.Duration {
	sidccMu.Lock()
	streak := sidccFailStreak[id] + 1
	sidccFailStreak[id] = streak
	idx := streak - 1
	if idx >= len(sidccBackoffSchedule) {
		idx = len(sidccBackoffSchedule) - 1
	}
	d := sidccBackoffSchedule[idx]
	if serverRetryAfter > d {
		d = serverRetryAfter
	}
	sidccResumeAt[id] = time.Now().Add(d)
	sidccMu.Unlock()
	saveRotateState()
	return d
}

func resetSIDCCBackoff(id int64) {
	sidccMu.Lock()
	delete(sidccResumeAt, id)
	delete(sidccFailStreak, id)
	sidccMu.Unlock()
	saveRotateState()
}

func noteExtensionSync(id int64) {
	extSyncMu.Lock()
	extSyncLastAt[id] = time.Now()
	extSyncMu.Unlock()
	resetSIDCCBackoff(id)
}

func extensionSyncedWithin(id int64, window time.Duration) bool {
	extSyncMu.Lock()
	last := extSyncLastAt[id]
	extSyncMu.Unlock()
	return !last.IsZero() && time.Since(last) < window
}

// sidccBackoffLeft 返回还要等多久，不在退避中返回 0。
func sidccBackoffLeft(id int64) time.Duration {
	sidccMu.Lock()
	defer sidccMu.Unlock()
	if left := time.Until(sidccResumeAt[id]); left > 0 {
		return left
	}
	return 0
}

func uniqueKeepOrder(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

// setCookieNames 把 Set-Cookie 头里的名字抽出来去重，只用于日志。
func setCookieNames(headers []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, h := range headers {
		name := h
		if i := strings.Index(name, "="); i > 0 {
			name = name[:i]
		}
		name = strings.TrimSpace(name)
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, name)
	}
	return out
}

// fetchRotateParams 抓 RotateCookiesPage，取会话标识、服务端指定的间隔，以及这一发
// 自己带回的 Set-Cookie。
func fetchRotateParams(cookie, proxyURL string) (string, time.Duration, []string, error) {
	status, setCookie, body, err := rotateGet(rotatePageURL, cookie, proxyURL)
	if err != nil {
		return "", 0, nil, err
	}
	if status != 200 {
		return "", 0, nil, fmt.Errorf("取轮转页返回 HTTP %d", status)
	}
	m := rotateInitRe.FindSubmatch(body)
	if m == nil {
		// 页面拿到了却没有 init(...)，最可能是 cookie 已失效跳到了登录页。
		return "", 0, nil, fmt.Errorf("轮转页里没有 init(...)（cookie 可能已失效）")
	}
	id := string(m[1])
	interval := defaultRotateInterval
	if sec, e := strconv.ParseFloat(string(m[3]), 64); e == nil && sec >= 60 && sec <= 3600 {
		interval = time.Duration(sec) * time.Second
	}
	return id, interval, setCookie, nil
}

// 下面两组 header 逐项抄自抓包（wireHeaders，不是 headers —— 后者不含 cookie）。
// 抓包里还有 sec-ch-ua-arch / -bitness / -form-factors / -full-version-list /
// -model / -platform-version / -wow64 和 x-browser-* / x-client-data /
// x-chrome-id-consistency-request，那些是 Chrome 自己贴的浏览器身份，我们贴了反而
// 会跟 TLS 指纹对不上，所以不贴。

// rotateGet 取轮转页。它在浏览器里是个 iframe 导航，所以 sec-fetch 那组跟普通
// XHR 完全不同（dest=iframe / mode=navigate / site=same-site），别套用默认值。
func rotateGet(url, cookie, proxyURL string) (int, []string, []byte, error) {
	return rotateDo("GET", url, map[string]string{
		"Cookie":                    cookie,
		"Accept":                    "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
		"Referer":                   "https://gemini.google.com/",
		"Sec-Fetch-Dest":            "iframe",
		"Sec-Fetch-Mode":            "navigate",
		"Sec-Fetch-Site":            "same-site",
		"Sec-Fetch-User":            "?1",
		"Upgrade-Insecure-Requests": "1",
		"Priority":                  "u=0, i",
	}, nil, proxyURL)
}

// rotatePostHeaders 是 POST /RotateCookies 那一发的完整头，调用方只补 Cookie。
func rotatePostHeaders() map[string]string {
	return map[string]string{
		"Accept":         "*/*",
		"Content-Type":   "application/json",
		"Origin":         "https://accounts.google.com",
		"Referer":        rotatePageURL,
		"Cache-Control":  "no-cache",
		"Pragma":         "no-cache",
		"Priority":       "u=1, i",
		"Sec-Fetch-Dest": "empty",
		"Sec-Fetch-Mode": "same-origin",
		"Sec-Fetch-Site": "same-origin",
	}
}

func rotatePost(url string, headers map[string]string, body []byte, proxyURL string) (
	int, []string, []byte, error) {
	return rotateDo("POST", url, headers, body, proxyURL)
}

// rotateDo 走跟正式请求同一个出口：保活从别的 IP 发，等于告诉上游这个会话在两处活动。
//
// 两条传输路径共用同一份 header。以前只有走代理那条调 applyChromeHeaders，直连那条
// 连 User-Agent 都不发 —— 同一个账号在上游看来会因为走没走代理而呈现两种客户端。
func rotateDo(method, url string, headers map[string]string, body []byte, proxyURL string) (
	int, []string, []byte, error) {
	var rdr io.Reader
	if body != nil {
		rdr = strings.NewReader(string(body))
	}
	merged := map[string]string{
		"User-Agent":      currentBrowserUA(),
		"Accept-Language": "en-US,en;q=0.9",
	}
	if !isFirefoxProfile() {
		for k, v := range chromeClientHints() {
			merged[k] = v
		}
	}
	for k, v := range headers {
		merged[k] = v
	}
	if proxyURL != "" {
		req, err := http.NewRequest(method, url, rdr)
		if err != nil {
			return 0, nil, nil, err
		}
		for k, v := range merged {
			req.Header.Set(k, v)
		}
		resp, err := getStdlibClient(proxyURL).Do(req)
		if err != nil {
			return 0, nil, nil, err
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		return resp.StatusCode, resp.Header.Values("Set-Cookie"), b, err
	}
	req, err := fhttp.NewRequest(method, url, rdr)
	if err != nil {
		return 0, nil, nil, err
	}
	for k, v := range merged {
		req.Header.Set(k, v)
	}
	resp, err := getTLSClient().Do(req)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header.Values("Set-Cookie"), b, err
}

// rotateAllAccounts 给池子里每个启用的账号做一次保活，返回下次该等多久。
//
// 保活失败本身**不计入健康度**：保活打的是 accounts.google.com，跟对话能不能用
// 是两码事。Chrome 导出的号保活一直 401，cookie 却还能用两小时左右，直接按 401
// 计数会把它们提前停掉。
//
// 但 401/403 说明凭据可能已经没了，这时打一次 /app 确认（checkAccountCookie，
// 跟面板「检测」同一个判据）：没有 SNlM0e 才记失败，连续 3 次自动停用；页面正常
// 就清零。之前保活 401 一概不管，死号一直显示健康、继续被挑中（#106）。
func rotateAllAccounts() time.Duration {
	if rtCfg().RotateIntervalMin == 0 {
		return time.Minute
	}
	interval := configuredRotateInterval()
	next := interval
	hasSkipped := false
	for _, a := range accountList() {
		if a.Status != "enabled" {
			continue
		}
		if left := accountRotateRemaining(a.ID, interval); left > 0 {
			hasSkipped = true
			if left < next {
				next = left
			}
			continue
		}
		iv, _, err := rotateAccount(a)
		if err != nil {
			logf("[rotate] 账号 #%d 保活失败: %v", a.ID, err)
			if rotateErrIsAuth(err) {
				if c := checkAccountCookie(a); !c.OK {
					logf("[rotate] 账号 #%d 保活被拒后检测登录态：%s", a.ID, c.Detail)
				}
			}
			continue
		}
		if !hasSkipped && iv > next {
			next = iv
		}
	}
	if next < firstRotateDelay {
		next = firstRotateDelay
	}
	return next
}

// rotateErrIsAuth 判断保活失败是不是凭据被拒（401/403），而不是网络错误或限流。
func rotateErrIsAuth(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "HTTP 401") || strings.Contains(msg, "HTTP 403")
}
