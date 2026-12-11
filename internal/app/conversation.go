package app

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"time"

	fhttp "github.com/bogdanfinn/fhttp"
	"github.com/google/uuid"
)

// convState 是一路 Gemini 原生会话的状态。整条会话绑定同一个 cookie / 出口，中途不换
// —— 换了 Gemini 就当成另一个会话，续接的 cid 失效。
type convState struct {
	cid, rid, rcid, tok26 string
	turn                  int    // 会话内轮次索引，填 inner[17]，逐轮 +1
	cookie                string // 会话绑定 cookie：登录号的 cookie，或匿名 /app 拿的 session
	sapisid               string // 登录态算 SAPISIDHASH 用；匿名为空
	isLogin               bool
	accountID             int64
	authuser              int // 登录号的账号序号（/u/N）；整条会话不变，匿名为 0
	proxyID               int64
	proxyURL              string
	updated      time.Time
	archived     bool            // a confirmed older reply; use BranchConversation, never append to it directly
	branched     bool            // cloned via KDNZr; must omit inner[49]=40 to keep copied history
	taskSession  bool            // true when this conversation runs in Gemini Task Session mode (inner[49]=40)
	sessionMeta  string          // compact session-scoped path/ID lines from system prompt, for fork/rewind update notices
	reqCtx       context.Context // transient per-request cancellation context; never persisted in convStore
	reqLatest    string          // transient per-request latest turn text for prepareContextFile
	reqHasTools  bool            // transient per-request flag to preserve tool instructions in contextFilePrompt
	preUpstream  bool            // transient flag: true if streamGenerateConv failed before sending StreamGenerate
	reqDeleted   bool            // transient flag: true if maybeAutoDeleteConv already scheduled deletion
}

type convFlight struct {
	cid  string
	ctx  context.Context
	done chan struct{}
}

const (
	// convTTL 是多轮会话默认保留时长（12 小时，对齐 Gemini 4 持久化隐式缓存窗口）；
	// 实际运行优先读取 rtCfg().ConvTTLMin。
	convTTL = 12 * time.Hour
	convMax = 4000
)

func currentConvTTL() time.Duration {
	if m := rtCfg().ConvTTLMin; m > 0 {
		return time.Duration(m) * time.Minute
	}
	return convTTL
}

var (
	convMu       sync.Mutex
	convStore    = map[string]*convState{}
	convInFlight = map[string]*convFlight{}
)

// convTake consumes an active head before generation. Confirmed old web turns
// are immutable; each request must branch to a different upstream chat.
func convTake(keys []string) (*convState, int) {
	convMu.Lock()
	found, foundIdx, orphans, deletedKeys := convTakeLocked(keys)
	convMu.Unlock()
	convPersistDelete(deletedKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
	return found, foundIdx
}

func convTakeLocked(keys []string) (*convState, int, []*convState, []string) {
	var expired []*convState
	var deletedKeys []string
	var found *convState
	foundIdx := 0
	ttl := currentConvTTL()
	for i := len(keys) - 2; i >= 0; i-- {
		st, ok := convStore[keys[i]]
		if !ok {
			continue
		}
		if time.Since(st.updated) > ttl {
			delete(convStore, keys[i])
			deletedKeys = append(deletedKeys, keys[i])
			expired = append(expired, st)
			continue
		}
		if !st.archived {
			delete(convStore, keys[i])
			deletedKeys = append(deletedKeys, keys[i])
		}
		cp := *st
		found, foundIdx = &cp, i+1
		break
	}
	return found, foundIdx, filterOrphanConvsLocked(expired), deletedKeys
}

// convTakeForCall takes a prefix match and registers an in-flight guard for active heads.
// If a deeper prefix is currently in-flight (e.g. client steer racing ahead of socket
// teardown on a multi-turn conversation with older archived anchors), wait briefly for it
// to archive/restore before consuming from convStore.
func convTakeForCall(keys []string, ctx context.Context) (*convState, int, func()) {
	findDeeperFlightLocked := func() (*convFlight, bool) {
		ttl := currentConvTTL()
		storeIdx := -1
		for i := len(keys) - 2; i >= 0; i-- {
			if st, ok := convStore[keys[i]]; ok && time.Since(st.updated) <= ttl {
				storeIdx = i
				break
			}
		}
		var fallback *convFlight
		for i := len(keys) - 2; i > storeIdx; i-- {
			if f := convInFlight[keys[i]]; f != nil {
				if f.ctx != nil && f.ctx.Err() != nil {
					return f, true
				}
				if fallback == nil {
					fallback = f
				}
			}
		}
		if fallback != nil {
			return fallback, true
		}
		return nil, false
	}

	convMu.Lock()
	if f, ok := findDeeperFlightLocked(); ok {
		convMu.Unlock()
		timer := time.NewTimer(250 * time.Millisecond)
		if ctx != nil && ctx.Done() != nil {
			select {
			case <-f.done:
			case <-ctx.Done():
			case <-timer.C:
			}
		} else {
			select {
			case <-f.done:
			case <-timer.C:
			}
		}
		timer.Stop()
		convMu.Lock()
	}
	found, foundIdx, orphans, deletedKeys := convTakeLocked(keys)
	var release func()
	if found != nil && !found.archived && foundIdx > 0 {
		key := keys[foundIdx-1]
		flight := &convFlight{cid: found.cid, ctx: ctx, done: make(chan struct{})}
		convInFlight[key] = flight
		var once sync.Once
		release = func() {
			once.Do(func() {
				convMu.Lock()
				if convInFlight[key] == flight {
					delete(convInFlight, key)
				}
				convMu.Unlock()
				close(flight.done)
			})
		}
	} else {
		release = func() {}
	}
	convMu.Unlock()
	convPersistDelete(deletedKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
	return found, foundIdx, release
}

// convPut 存一路会话，超量就按最旧的淘汰一批。
func convPut(key string, st *convState) {
	if key == "" {
		return
	}
	convMu.Lock()
	if st.archived {
		if existing, ok := convStore[key]; ok && !existing.archived {
			convMu.Unlock()
			return
		}
	}
	snapshot := *st
	clearConvTransient(&snapshot)
	snapshot.updated = time.Now()
	convStore[key] = &snapshot
	var evicted []*convState
	var deletedKeys []string
	if len(convStore) > convMax {
		// 简单淘汰：删掉过期的；还超就删最旧的一小批。
		ttl := currentConvTTL()
		var oldestK string
		var oldestT time.Time
		first := true
		for k, v := range convStore {
			if time.Since(v.updated) > ttl {
				evicted = append(evicted, v)
				delete(convStore, k)
				deletedKeys = append(deletedKeys, k)
				continue
			}
			if first || v.updated.Before(oldestT) {
				oldestK, oldestT, first = k, v.updated, false
			}
		}
		if len(convStore) > convMax && oldestK != "" {
			evicted = append(evicted, convStore[oldestK])
			delete(convStore, oldestK)
			deletedKeys = append(deletedKeys, oldestK)
		}
	}
	orphans := filterOrphanConvsLocked(evicted)
	convMu.Unlock()
	convPersistPut(key, &snapshot)
	convPersistDelete(deletedKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
}

func clearConvTransient(st *convState) {
	st.reqCtx = nil
	st.reqLatest = ""
	st.reqHasTools = false
	st.preUpstream = false
	st.reqDeleted = false
}

// convRestoreIfAbsent restores an active head if a pre-upstream failure prevented
// StreamGenerate from ever being sent and no newer entry replaced the key.
func convRestoreIfAbsent(key string, st *convState) {
	if key == "" || st == nil {
		return
	}
	convMu.Lock()
	if _, ok := convStore[key]; ok {
		convMu.Unlock()
		return
	}
	snapshot := *st
	clearConvTransient(&snapshot)
	snapshot.updated = time.Now()
	convStore[key] = &snapshot
	convMu.Unlock()
	convPersistPut(key, &snapshot)
}

func sleepWithCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx == nil || ctx.Err() == nil
	}
	if ctx == nil {
		time.Sleep(d)
		return true
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func filterOrphanConvsLocked(removed []*convState) []*convState {
	if len(removed) == 0 {
		return nil
	}
	liveCIDs := make(map[string]bool, len(convStore)+len(convInFlight))
	for _, v := range convStore {
		if v.cid != "" {
			liveCIDs[v.cid] = true
		}
	}
	for _, f := range convInFlight {
		if f != nil && f.cid != "" {
			liveCIDs[f.cid] = true
		}
	}
	seen := map[string]bool{}
	var out []*convState
	for _, st := range removed {
		if st == nil || st.cid == "" || liveCIDs[st.cid] || seen[st.cid] {
			continue
		}
		seen[st.cid] = true
		cp := *st
		out = append(out, &cp)
	}
	return out
}

// convSweep removes expired multi-turn entries and triggers auto-deletion for
// web conversations that no longer have any live head or branch anchor.
func convSweep() {
	ttl := currentConvTTL()
	convMu.Lock()
	var expired []*convState
	var deletedKeys []string
	for k, v := range convStore {
		if time.Since(v.updated) > ttl {
			expired = append(expired, v)
			delete(convStore, k)
			deletedKeys = append(deletedKeys, k)
		}
	}
	orphans := filterOrphanConvsLocked(expired)
	convMu.Unlock()
	convPersistDelete(deletedKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func convPersistPut(key string, st *convState) {
	if dbw == nil || key == "" || st == nil || !st.isLogin || st.accountID <= 0 || st.cid == "" {
		return
	}
	cols := []string{
		"prefix_key", "cid", "rid", "rcid", "tok26", "turn",
		"account_id", "authuser", "proxy_id", "proxy_url",
		"archived", "branched", "task_session", "session_meta", "updated_at",
	}
	_, _ = dbw.Exec(upsert("conversations", cols, []string{"prefix_key"}),
		key, st.cid, st.rid, st.rcid, st.tok26, st.turn,
		st.accountID, st.authuser, st.proxyID, st.proxyURL,
		boolToInt(st.archived), boolToInt(st.branched), boolToInt(st.taskSession),
		st.sessionMeta, st.updated.Unix(),
	)
}

func convPersistDelete(keys ...string) {
	if dbw == nil || len(keys) == 0 {
		return
	}
	for _, k := range keys {
		if k != "" {
			_, _ = dbw.Exec(`DELETE FROM conversations WHERE prefix_key=?`, k)
		}
	}
}

// loadConversations restores non-expired signed-in multi-turn states from DB on startup
// and schedules auto-deletion for web conversations that expired while the server was down.
func loadConversations() {
	if dbw == nil {
		return
	}
	rows, err := dbw.Query(`SELECT prefix_key, cid, rid, rcid, tok26, turn, account_id, authuser, proxy_id, proxy_url, archived, branched, task_session, COALESCE(session_meta, ''), updated_at FROM conversations`)
	if err != nil {
		logf("[conv] 从 DB 恢复会话失败: %v", err)
		return
	}
	defer rows.Close()

	ttl := currentConvTTL()
	now := time.Now()
	var expired []*convState
	var staleKeys []string
	loaded := 0

	convMu.Lock()
	for rows.Next() {
		var key, cid, rid, rcid, tok26, proxyURL, sessionMeta string
		var turn, authuser, archived, branched, taskSession int
		var accountID, proxyID, updatedUnix int64
		if err := rows.Scan(&key, &cid, &rid, &rcid, &tok26, &turn, &accountID, &authuser, &proxyID, &proxyURL, &archived, &branched, &taskSession, &sessionMeta, &updatedUnix); err != nil {
			continue
		}
		updated := time.Unix(updatedUnix, 0)
		acct := accountByID(accountID)
		st := &convState{
			cid:         cid,
			rid:         rid,
			rcid:        rcid,
			tok26:       tok26,
			turn:        turn,
			isLogin:     true,
			accountID:   accountID,
			authuser:    authuser,
			proxyID:     proxyID,
			proxyURL:    proxyURL,
			updated:     updated,
			archived:    archived != 0,
			branched:    branched != 0,
			taskSession: taskSession != 0,
			sessionMeta: sessionMeta,
		}
		if acct != nil && acct.Cookie != "" {
			st.cookie = acct.Cookie
			st.sapisid = extractSAPISID(acct.Cookie)
		}
		if now.Sub(updated) > ttl || acct == nil || acct.Status != "enabled" || acct.AuthUser != authuser || acct.Cookie == "" {
			staleKeys = append(staleKeys, key)
			if acct != nil && acct.Cookie != "" {
				expired = append(expired, st)
			}
			continue
		}
		convStore[key] = st
		loaded++
	}
	orphans := filterOrphanConvsLocked(expired)
	convMu.Unlock()

	convPersistDelete(staleKeys...)
	for _, st := range orphans {
		maybeAutoDeleteConv(st)
	}
	if loaded > 0 || len(orphans) > 0 {
		logf("[conv] 启动恢复 %d 条多轮会话状态，清理 %d 条停机期间过期孤儿会话", loaded, len(orphans))
	}
}

var scheduleConvDelete = deleteConvAsync

func maybeAutoDeleteConv(st *convState) {
	if st == nil || st.reqDeleted || !rtCfg().AutoDeleteConversation || !st.isLogin || !webConversationID.MatchString(st.cid) {
		return
	}
	st.reqDeleted = true
	scheduleConvDelete(*st)
}

func maybeAutoDeleteOrphanConv(st *convState) {
	if st == nil || st.reqDeleted || st.cid == "" {
		return
	}
	convMu.Lock()
	orphans := filterOrphanConvsLocked([]*convState{st})
	convMu.Unlock()
	for _, orphan := range orphans {
		maybeAutoDeleteConv(orphan)
	}
}

func deleteConvAsync(st convState) {
	go func() {
		cookie, sapisid, authuser := st.cookie, st.sapisid, st.authuser
		if acct := accountByID(st.accountID); acct != nil && acct.Cookie != "" {
			cookie = acct.Cookie
			sapisid = extractSAPISID(acct.Cookie)
			authuser = acct.AuthUser
		}
		if cookie == "" {
			return
		}
		xsrf, err := getXSRF(cookie, authuser, st.proxyURL)
		if err != nil {
			logf("[autodel] 多轮会话 %s 取 XSRF 失败，跳过删除: %v", st.cid, err)
			return
		}
		deleteConversation(st.cid, cookie, sapisid, xsrf, st.proxyURL, authuser)
	}()
}

// canonicalMessages retains the semantic message structure, including tools.
// JSON escaping makes embedded control characters unambiguous.
func canonicalMessages(messages []map[string]interface{}) string {
	b, _ := json.Marshal(normalizeConversationMessages(messages))
	return string(b)
}

func hashStr(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

var rcidRe = regexp.MustCompile(`"(rc_[A-Za-z0-9_-]{6,})"`)

// candidateID 取帧里的回复候选 id：inner[4][0][0]（rc_xxx）。
func candidateID(f []interface{}) string {
	if len(f) <= 4 {
		return ""
	}
	cands, ok := f[4].([]interface{})
	if !ok || len(cands) == 0 {
		return ""
	}
	first, ok := cands[0].([]interface{})
	if !ok || len(first) == 0 {
		return ""
	}
	if s, ok := first[0].(string); ok && strings.HasPrefix(s, "rc_") {
		return s
	}
	return ""
}

// parseConvIDs 从 StreamGenerate 响应里取续接要用的四样：cid=[1][0]、rid=[1][1]、
// tok26=帧[26]、rcid=帧[4][0][0] 的 rc_xxx（登录态续接第 3 位要用它，匿名为空）。
// rcid 要从解开的内层 JSON 里取：外层原始串里引号是转义的（\"rc_xxx\"），
// 正则 "(rc_…)" 匹配不上，正则只留作兜底。
func parseConvIDs(raw string) (cid, rid, rcid, tok26 string) {
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "[[") {
			continue
		}
		var arr []interface{}
		if json.Unmarshal([]byte(line), &arr) != nil {
			continue
		}
		for _, it := range arr {
			row, ok := it.([]interface{})
			if !ok || len(row) < 3 || row[0] != "wrb.fr" {
				continue
			}
			payload, ok := row[2].(string)
			if !ok {
				continue
			}
			var f []interface{}
			if json.Unmarshal([]byte(payload), &f) != nil {
				continue
			}
			if len(f) > 1 {
				if meta, ok := f[1].([]interface{}); ok && len(meta) >= 2 {
					if s, ok := meta[0].(string); ok && s != "" {
						cid = s
					}
					if s, ok := meta[1].(string); ok && s != "" {
						rid = s
					}
				}
			}
			if len(f) > 26 {
				if s, ok := f[26].(string); ok && s != "" {
					tok26 = s
				}
			}
			if s := candidateID(f); s != "" {
				rcid = s
			}
		}
	}
	if rcid == "" {
		if m := rcidRe.FindStringSubmatch(raw); m != nil {
			rcid = m[1]
		}
	}
	return
}

// getAnonSession 匿名 GET /app 拿一份 session cookie（NID/COMPASS 等），给匿名多轮当会话
// 载体。续接请求必须每轮带上它，否则被服务端当新会话（实测不带 0/4 通、带 4/4 通）。
// 必须走跟正式请求同一出口。
func getAnonSession(proxyURL string) (string, error) {
	req := func() (*http.Response, io.ReadCloser, []string, error) {
		if proxyURL != "" {
			r, err := http.NewRequest("GET", "https://gemini.google.com/app", nil)
			if err != nil {
				return nil, nil, nil, err
			}
			applyChromeHeaders(r)
			for k, v := range appPageHeaders() {
				r.Header.Set(k, v)
			}
			resp, err := getStdlibClient(proxyURL).Do(r)
			if err != nil {
				return nil, nil, nil, err
			}
			return resp, resp.Body, resp.Header.Values("Set-Cookie"), nil
		}
		r, err := fhttp.NewRequest("GET", "https://gemini.google.com/app", nil)
		if err != nil {
			return nil, nil, nil, err
		}
		applyBrowserFHeaders(r)
		for k, v := range appPageHeaders() {
			r.Header.Set(k, v)
		}
		resp, err := getTLSClient().Do(r)
		if err != nil {
			return nil, nil, nil, err
		}
		return nil, resp.Body, resp.Header.Values("Set-Cookie"), nil
	}
	_, body, setCookies, err := req()
	if err != nil {
		return "", err
	}
	if body != nil {
		io.Copy(io.Discard, body)
		body.Close()
	}
	var pairs []string
	seen := map[string]bool{}
	for _, sc := range setCookies {
		nv := strings.SplitN(sc, ";", 2)[0]
		name := strings.TrimSpace(strings.SplitN(nv, "=", 2)[0])
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		pairs = append(pairs, strings.TrimSpace(nv))
	}
	if len(pairs) == 0 {
		return "", fmt.Errorf("匿名 /app 没返回 Set-Cookie")
	}
	return strings.Join(pairs, "; "), nil
}

var errConvAccountDisabled = errors.New("会话原账号已停用、移除或变更")

// convAccountUnusableError 是会话绑定的登录号取不到 XSRF：cookie 失效或被拦。
// 新会话据此换下一个号；续接的会话绑死在这个号上，只能报错。
type convAccountUnusableError struct {
	AccountID int64
	Err       error
}

func (e *convAccountUnusableError) Error() string { return "取 XSRF 失败: " + e.Err.Error() }
func (e *convAccountUnusableError) Unwrap() error { return e.Err }

// convXSRF 给登录态会话取 XSRF，失败时的处理跟单轮路径（gemini.go 挑号那段）一致：
// 先强制轮转一次再重取，救回来就把新 cookie 换进会话；救不回来且是 cookie 的错
// （xsrfErrBlamesCookie）就记一次失败。之前这里失败直接返回，不计数也不换号，
// 开着 multi_turn 时死号的 fail_count 永远是 0、一直显示健康，新会话每次轮到它都失败。
func convXSRF(conv *convState, proxyURL string) (string, error) {
	tok, err := getXSRF(conv.cookie, conv.authuser, proxyURL)
	if err == nil {
		return tok, nil
	}
	if acct := accountByID(conv.accountID); acct != nil {
		if _, _, rerr := rotateAccount(*acct); rerr == nil {
			if fresh := accountByID(conv.accountID); fresh != nil {
				if tok2, err2 := getXSRF(fresh.Cookie, fresh.AuthUser, proxyURL); err2 == nil {
					logf("[cookie] 账号 #%d 轮转后恢复可用", fresh.ID)
					conv.cookie = fresh.Cookie
					conv.sapisid = extractSAPISID(fresh.Cookie)
					return tok2, nil
				}
			}
		}
	}
	if xsrfErrBlamesCookie(err) {
		markCookieByStatus(conv.accountID, 401, err.Error())
	}
	logf("[conv] 账号 #%d 不可用：%v", conv.accountID, err)
	return "", &convAccountUnusableError{AccountID: conv.accountID, Err: err}
}

// streamGenerateConv 发一路会话的一轮。turn==0 是首轮（建会话），>0 是续接（只发新消息）。
// 整条会话绑定 conv.cookie / conv.proxyID，中途不换号不换出口。成功后回填 conv 的
// cid/rid/rcid/tok26 和 turn+1，供下一轮续接。
func streamGenerateConv(prompt string, mc ModelConfig, conv *convState, pending []pendingUpload,
	onDelta, onReasoning func(string)) (*StreamResult, error) {
	conv.preUpstream = true
	if conv.reqCtx != nil {
		if err := conv.reqCtx.Err(); err != nil {
			return &StreamResult{}, err
		}
	}
	p, slotOK, slotErr := acquireSlot(conv.proxyID)
	if !slotOK {
		return &StreamResult{}, slotErr
	}
	defer releaseSlot(p.ID)
	proxyURL := p.URL
	pickedOK := p.ID > 0
	if conv.archived {
		if conv.proxyID != p.ID || conv.proxyURL != proxyURL {
			return &StreamResult{AccountID: conv.accountID}, fmt.Errorf("网页分支的原出口不可用")
		}
		account := accountByID(conv.accountID)
		if account == nil || account.Status != "enabled" || account.AuthUser != conv.authuser {
			return &StreamResult{AccountID: conv.accountID}, fmt.Errorf("网页分支的原账号已停用、移除或变更")
		}
		conv.cookie, conv.sapisid = account.Cookie, extractSAPISID(account.Cookie)
	} else if conv.turn > 0 && conv.isLogin && conv.accountID > 0 {
		// 长时间闲置后续接：从账号池同步最新轮转过的 cookie，避免拿旧快照白跑一次 XSRF 失败；
		// 若原账号已被手动停用、移除或 authuser 变更，直接拒绝继续使用旧快照。
		acct := accountByID(conv.accountID)
		if acct == nil || acct.Status != "enabled" || acct.AuthUser != conv.authuser || acct.Cookie == "" {
			return &StreamResult{AccountID: conv.accountID}, &convAccountUnusableError{
				AccountID: conv.accountID,
				Err:       fmt.Errorf("%w (#%d)", errConvAccountDisabled, conv.accountID),
			}
		}
		conv.cookie = acct.Cookie
		conv.sapisid = extractSAPISID(acct.Cookie)
	}

	// 首轮定出口；续接沿用会话原出口（acquireSlot 已优先，但拿不到原出口时只能换，
	// 换了续接大概率失败，靠调用方回退到全量重发兜底）。
	if conv.turn == 0 {
		conv.proxyID = p.ID
		conv.proxyURL = proxyURL
		// 匿名首轮：没有登录 cookie，就地拿一份 session cookie 当会话载体。
		if conv.cookie == "" && !conv.isLogin {
			c, err := getAnonSession(proxyURL)
			if err != nil {
				return &StreamResult{ProxyID: p.ID, ProxyName: p.Name}, fmt.Errorf("建匿名会话失败: %w", err)
			}
			conv.cookie = c
		}
	}

	// 登录态每轮要带 at（XSRF）；匿名不要。
	xsrf := ""
	if conv.isLogin && conv.cookie != "" {
		tok, err := convXSRF(conv, proxyURL)
		if err != nil {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, err
		}
		xsrf = tok
	}

	branched := conv.archived
	if branched {
		child, err := branchWebConversation(conv, xsrf, proxyURL)
		if err != nil {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, err
		}
		*conv = child
		logf("[conv] 从旧轮次创建独立网页分支 turn=%d", conv.turn)
	}
	files, err := uploadAttachments(pending, conv.cookie, conv.authuser, proxyURL)
	if err != nil {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, err
	}
	budget := rtCfg().MaxPromptBytes
	if ctxPrompt, ctxFiles, used, ferr := prepareContextFile(prompt, conv.reqLatest, budget, conv.cookie, conv.authuser, proxyURL, conv.reqHasTools); ferr != nil {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, ferr
	} else if used {
		prompt = ctxPrompt
		files = append(files, ctxFiles...)
	}
	if budget > 0 && len(prompt) > budget {
		if branched {
			maybeAutoDeleteConv(conv)
		}
		return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, &PromptTooLongError{
			Bytes: len(prompt), Budget: budget, HasCookie: conv.cookie != "" && conv.isLogin,
		}
	}
	inner := make([]interface{}, innerSlots)
	inner[0] = webMessage(prompt, files)
	inner[1] = []interface{}{"en"}
	if conv.turn == 0 {
		inner[2] = []interface{}{"", "", "", nil, nil, nil, nil, nil, nil, ""}
	} else {
		// 续接：[cid, rid, rcid(登录)/""(匿名), null×6, tok26]
		inner[2] = []interface{}{conv.cid, conv.rid, conv.rcid,
			nil, nil, nil, nil, nil, nil, conv.tok26}

	}
	inner[6] = []interface{}{0}
	inner[7] = 1
	inner[10] = 1
	inner[11] = 0
	inner[17] = []interface{}{[]interface{}{conv.turn}}
	inner[18] = 0
	inner[27] = 1
	inner[30] = []interface{}{4}
	inner[41] = []interface{}{1}
	inner[53] = 0
	reqUUID := uuid.NewString()
	inner[59] = reqUUID
	inner[61] = []interface{}{}
	inner[68] = 1
	mode := mc.wireMode(conv.isLogin) // 匿名续接也带 /app 拿的 session cookie，不能拿 cookie 非空判登录
	inner[79] = mode
	tw := mc.thinkWire()
	inner[80] = tw
	inner[91] = 0
	inner[96] = 0
	if tw != thinkingNormal {
		inner[96] = 1
	}
	applyNoHangSlots(inner, mc.Mode, conv.isLogin,
		conv.isLogin && paidAccount(conv.cookie, conv.sapisid, xsrf, proxyURL, conv.authuser), tw)
	// KDNZr 网页分支带上 inner[49]=40 会丢失已复制历史（4 Hydrogen / Auto / 4 Neon 实测均如此）；
	// 非专用媒体工具模型在分支及其后续续接中去掉 inner[49] 即可保留分支上下文。
	if (branched || conv.branched) && mc.Tool == 0 {
		inner[49] = nil
	}
	conv.taskSession = inner[49] == 40

	innerJSON, _ := json.Marshal(inner)
	outerJSON, _ := json.Marshal([]interface{}{nil, string(innerJSON)})

	buildBody := func(at string) string {
		form := url.Values{}
		form.Set("f.req", string(outerJSON))
		if at != "" {
			form.Set("at", at)
		}
		return form.Encode()
	}
	body := buildBody(xsrf)

	geminiHeaders := buildGeminiHeaders(conv.cookie, conv.sapisid, mc.HexID)
	setAuthUserHeaders(geminiHeaders, conv.authuser)
	geminiHeaders["x-goog-ext-525001261-jspb"] = buildModelHeader(mc.HexID, mode, mc.thinkWire(), uuid.NewString())
	geminiHeaders["x-goog-ext-525005358-jspb"] = fmt.Sprintf(`["%s",1]`, reqUUID)

	reqid := time.Now().UnixNano() % 1000000
	endpoint := fmt.Sprintf(
		"%s/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?bl=%s&hl=en&_reqid=%d&rt=c",
		geminiBase(conv.authuser), currentBL(proxyURL), reqid)

	tracker := &deltaTracker{}
	rtracker := &deltaTracker{}
	strictCheck := strictLineCheck(mc, func() int64 { return conv.accountID })
	var lineCB func(string) error
	if onDelta != nil || onReasoning != nil || strictCheck != nil {
		lineCB = func(line string) error {
			if strictCheck != nil {
				if err := strictCheck(line); err != nil {
					return err
				}
			}
			// 出错话术在吐给客户端之前拦下，中断读取走重试（见 gemini.go 同一处）。
			if failureReplyInLine(line) {
				return errUpstreamFailureReply
			}
			if onReasoning != nil {
				if r := reasoningInLine(line); r != "" {
					if d := rtracker.Push(r); d != "" {
						onReasoning(d)
					}
				}
			}
			if onDelta == nil {
				return nil
			}
			for _, t := range renderedTextsInLine(line, false) {
				if d := tracker.Push(t); d != "" {
					onDelta(d)
				}
			}
			return nil
		}
	}

	ctx := conv.reqCtx
	if ctx == nil {
		ctx = context.Background()
	}
	attempts := rtCfg().RetryAttempts
	if attempts < 1 {
		attempts = 1
	}
	t0 := time.Now()
	var lastErr error
	for attempt := 0; attempt < attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			lastErr = err
			break
		}
		conv.preUpstream = false
		statusCode, raw, ttfb, setCookie, err := doGeminiRequestCtx(ctx, endpoint, body, geminiHeaders, proxyURL, lineCB)
		if len(setCookie) > 0 && conv.cookie != "" {
			if merged := mergeSetCookie(conv.cookie, setCookie); merged != conv.cookie {
				conv.cookie = merged
				if conv.isLogin && conv.accountID > 0 {
					updateAccountCookie(conv.accountID, merged)
				}
			}
		}
		// 降级：同一个号重试还是降级，直接交给上层（见 gemini.go 同一处）。
		var mde *ModelDowngradedError
		if errors.As(err, &mde) {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID,
				UpstreamModel: mde.Reported, TotalMs: time.Since(t0).Milliseconds(),
				Emitted: tracker.emitted, EmittedReasoning: rtracker.emitted}, err
		}
		if err != nil || statusCode != 200 || !hasContentFrame(string(raw)) {
			if err == nil && statusCode == 200 {
				lastErr = fmt.Errorf("续接无内容帧（会话可能已失效，raw %d 字节）", len(raw))
			} else if err != nil {
				lastErr = err
			} else {
				lastErr = fmt.Errorf("upstream HTTP %d: %s", statusCode, truncate(string(raw), 160))
			}
			if ctx.Err() != nil {
				lastErr = ctx.Err()
				break
			}
			// 出错话术跟出口无关，不记进代理健康度
			if pickedOK && !errors.Is(err, errUpstreamFailureReply) {
				recordProxyResult(p.ID, false, lastErr.Error())
			}
			if tracker.emitted != "" || rtracker.emitted != "" {
				break
			}
			if !retryAfterTimeout(err) {
				logf("上游超时，retry_on_timeout 关着，不再重试: %v", err)
				break
			}
			if attempt < attempts-1 {
				if errors.Is(err, errUpstreamFailureReply) {
					logf("retry %d/%d: %v", attempt+1, attempts, err)
				}
				if !sleepWithCtx(ctx, time.Duration(rtCfg().RetryDelaySec)*time.Second) {
					lastErr = ctx.Err()
					break
				}
			}
			continue
		}
		// 非流式没有 lineCB，在这里补判出错话术。续接状态还没回填，重发仍接在上一轮后面。
		if hasFailureReply(string(raw)) {
			lastErr = errUpstreamFailureReply
			if tracker.emitted != "" || rtracker.emitted != "" {
				break
			}
			if attempt < attempts-1 {
				logf("retry %d/%d: %v", attempt+1, attempts, lastErr)
				if !sleepWithCtx(ctx, time.Duration(rtCfg().RetryDelaySec)*time.Second) {
					lastErr = ctx.Err()
					break
				}
			}
			continue
		}
		// 成功：回填续接状态。
		cid, rid, rcid, tok26 := parseConvIDs(string(raw))
		if branched && cid != conv.cid {
			return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, fmt.Errorf("网页分支续接未使用已复制的会话")
		}
		if cid != "" {
			conv.cid = cid
		}
		if rid != "" {
			conv.rid = rid
		}
		if rcid != "" {
			conv.rcid = rcid
		}
		conv.tok26 = tok26 // 每轮更新（可能为空）
		conv.turn++
		if pickedOK {
			recordProxyResult(p.ID, true, "")
		}
		result := &StreamResult{
			Emitted:          tracker.emitted,
			EmittedReasoning: rtracker.emitted,
			Raw:              string(raw),
			Reasoning:        extractReasoning(string(raw)),
			UpstreamModel:    extractUpstreamModel(string(raw)),
			ProxyID:          p.ID,
			ProxyName:        p.Name,
			AccountID:        conv.accountID,
			TTFBMs:           ttfb,
			TotalMs:          time.Since(t0).Milliseconds(),
		}
		fetchUnrequestedMedia(mc, result, conv.cookie, conv.sapisid, xsrf, proxyURL, conv.authuser)
		return result, nil
	}
	if branched {
		maybeAutoDeleteConv(conv)
	}
	return &StreamResult{ProxyID: p.ID, ProxyName: p.Name, AccountID: conv.accountID}, lastErr
}

// callGeminiConv 是多轮开启时的入口：按历史前缀识别续接。
//   - 命中已知历史前缀 → 发全部新增消息（user 或 tool 结果），历史留服务端。
//   - 没命中 → 新建会话，首轮发全量拼接的历史（含 tools 指令，把当前上下文交给服务端）。
//
// 工具结果和图片只发送新增部分。无登录态的会话不能引用图片，改用登录号建会话。
func callGeminiConv(messages []map[string]interface{}, mc ModelConfig,
	tools []map[string]interface{}, toolChoice interface{},
	onDelta, onReasoning func(string), options ...conversationOptions) (string, []ToolCall, *StreamResult, error) {
	messages = normalizeConversationMessages(messages)
	var opt conversationOptions
	if len(options) > 0 {
		opt = options[0]
	}
	scope := convScopeKey(mc, tools, toolChoice, opt.requestScope)
	prefixKeys := convPrefixKeys(messages, scope, opt.normalizeToolIDs)
	conv, prefixLen, releaseFlight := convTakeForCall(prefixKeys, opt.ctx)
	defer releaseFlight()
	if conv != nil && conv.archived && conv.taskSession && rtCfg().BranchKeepTaskSession {
		logf("[conv] 旧轮次属于 Task Session，按配置新建高速 Task Session 重发历史（不走慢速 KDNZr）")
		releaseFlight()
		conv, prefixLen = nil, 0
	}
	if conv != nil && !conv.isLogin && containsConversationImage(messages[prefixLen:]) {
		releaseFlight()
		conv, prefixLen = nil, 0
	}
	fresh := conv == nil
	pending, err := collectImages(messages[prefixLen:], "")
	if err != nil {
		if !fresh && !conv.archived {
			convRestoreIfAbsent(prefixKeys[prefixLen-1], conv)
		}
		return "", nil, nil, &attachmentInputError{err}
	}

	var parent convState
	if !fresh {
		parent = *conv
	}
	currSessionMeta := extractSessionMeta(messages)
	var prompt, latest string
	hasTools := hasToolsForPrompt(tools, toolChoice)
	if fresh {
		// 首轮带上 tools 指令：模型要靠它知道怎么吐 tool_call 围栏，续接轮不再重发
		//（指令已在服务端首轮历史里）。
		prompt, _ = messagesToPrompt(messages, tools, toolChoice)
		latest = latestContextForFile(messages, rtCfg().MaxPromptBytes)
		logf("[conv] 新会话，首轮发 %d 字节（tools=%d）", len(prompt), len(tools))
	} else {
		delta := messages[prefixLen:]
		prompt = buildPrompt(delta, nil, nil)
		if sysDiff := systemContextDiff(conv.sessionMeta, currSessionMeta); sysDiff != "" {
			if prompt != "" {
				prompt = sysDiff + "\n\n" + prompt
			} else {
				prompt = sysDiff
			}
		}
		latest = latestContextForFile(delta, rtCfg().MaxPromptBytes)
		if hasTools && (conv.archived || deltaContainsUserMessage(delta)) {
			prompt += "\n\n[System reminder]: If you need tools, reply with one or more ```tool_call``` blocks (one JSON object per block; independent calls can be emitted together in parallel) and nothing else. Never output [Tool result for ...] or [Assistant]: lines."
		}
		logf("[conv] 续接命中 turn=%d，只发 %d 字节（新增 %d 条消息，历史留服务端）", conv.turn, len(prompt), len(delta))
	}

	// strict_model 换号只对新会话做：续接的会话绑死在原来的号上，降级了只记冷却、
	// 报错作废这路会话，客户端重试时当新会话全量重发，自然挑到别的号。
	exclude := map[int64]bool{}
	var res *StreamResult
	for try := 0; try < maxCookieTries; try++ {
		if fresh {
			conv = &convState{}
			// 有 cookie 池就用登录号（能力更全），否则匿名（首轮就地拿 session cookie）。
			// 图片必须使用登录号；挑号会更新 last_used_at，匿名优先时不预占。
			if !anonFirstEligible(mc, len(pending) > 0) {
				a, _, perr := pickAccountForModel(mc, exclude)
				if perr != nil {
					// 换号时已经没号可挑：上一个号是取不到 XSRF，就报它，别说成降级
					var unusable *convAccountUnusableError
					if try > 0 && errors.As(err, &unusable) {
						break
					}
					var last *ModelDowngradedError
					if try > 0 && errors.As(err, &last) {
						// 换号时已经没号可挑：报上一个号真实的降级，补上解冻时间
						last.RetryAfter = perr.(*ModelDowngradedError).RetryAfter
						break
					}
					return "", nil, &StreamResult{}, perr
				}
				if a == nil {
					if try > 0 && (!rtCfg().FallbackAnon || modelNeedsLogin(mc)) {
						break
					}
					if modelNeedsLogin(mc) {
						return "", nil, &StreamResult{}, fmt.Errorf("%s requires a signed-in Google account cookie", mc.Upstream)
					}
				} else {
					conv.cookie = a.Cookie
					conv.sapisid = extractSAPISID(a.Cookie)
					conv.isLogin = true
					conv.accountID = a.ID
					conv.authuser = a.AuthUser
					conv.proxyID = a.ProxyID
				}
			}
		}
		if len(pending) > 0 && !conv.isLogin {
			return "", nil, nil, &attachmentInputError{errors.New("image input needs an available Google account cookie")}
		}
		conv.reqCtx = opt.ctx
		conv.reqLatest = latest
		conv.reqHasTools = hasTools
		res, err = runConversationTurn(prompt, mc, conv, pending, onDelta, onReasoning)
		conv.reqCtx = nil
		conv.reqLatest = ""
		conv.reqHasTools = false
		// 新会话的号取不到 XSRF（convXSRF 里已记过失败）：排除它，换下一个号。
		var unusable *convAccountUnusableError
		if fresh && errors.As(err, &unusable) && unusable.AccountID > 0 {
			exclude[unusable.AccountID] = true
			continue
		}
		if !retryOnAnotherAccount(res, err, mc, exclude) || !fresh {
			break
		}
	}
	if err != nil {
		if !fresh && !parent.archived {
			if conv != nil && conv.preUpstream {
				var unusable *convAccountUnusableError
				if !(errors.As(err, &unusable) && (xsrfErrBlamesCookie(unusable.Err) || errors.Is(err, errConvAccountDisabled))) {
					if conv.cid == parent.cid && conv.cookie != "" {
						parent.cookie = conv.cookie
						parent.sapisid = conv.sapisid
					}
					convRestoreIfAbsent(prefixKeys[prefixLen-1], &parent)
					return "", nil, res, err
				}
			} else if (errors.Is(err, context.Canceled) || (opt.ctx != nil && errors.Is(opt.ctx.Err(), context.Canceled))) &&
				parent.isLogin && webConversationID.MatchString(parent.cid) && strings.HasPrefix(parent.rid, "r_") {
				// On client cancellation after hitting upstream (e.g. steering mid-flight),
				// preserve the pre-turn state as an archived branch anchor so the immediate
				// follow-up can branch cleanly via KDNZr without racing on parent.cid.
				parent.archived = true
				convPut(prefixKeys[prefixLen-1], &parent)
				return "", nil, res, err
			}
		}
		// The old head was consumed before generation; an ambiguous failure must
		// not restore it as an active head because the upstream may already have advanced.
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return "", nil, res, err
	}
	text := extractResponseText(res.Raw)
	var toolCalls []ToolCall
	var dropped string
	if len(tools) > 0 {
		text, toolCalls, dropped = parseToolCallsDiag(text)
	}
	// 文本模型被上游切去生图 / 音乐（#105）：产物附在正文后面，续接历史也按这份正文记。
	if len(res.Artifacts) > 0 {
		text = appendArtifactMarkdown(text, res.Artifacts)
	}
	if text == "" && len(toolCalls) == 0 && dropped != "" {
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return "", nil, res, fmt.Errorf("upstream reply had only an unparseable tool_call block (%s; raw %d bytes)", dropped, len(res.Raw))
	}
	if text == "" && len(toolCalls) == 0 {
		releaseFlight()
		maybeAutoDeleteOrphanConv(conv)
		return "", nil, res, fmt.Errorf("upstream returned no content frame (raw %d bytes)", len(res.Raw))
	}
	// Keep an old turn only after we confirmed the upstream moved past it.
	// Never resurrect an active head after a failure or cache an anonymous anchor.
	if !fresh && !parent.archived && parent.isLogin && webConversationID.MatchString(parent.cid) &&
		strings.HasPrefix(parent.rid, "r_") && conv.cid == parent.cid && conv.rid != "" && conv.rid != parent.rid {
		parent.archived = true
		convPut(prefixKeys[prefixLen-1], &parent)
	}
	// Save the exact logical assistant turn, including tool calls.
	conv.sessionMeta = currSessionMeta
	keys := convPrefixKeys(conversationMessagesWithReply(messages, text, toolCalls), scope, opt.normalizeToolIDs)
	if len(keys) > 0 {
		convPut(keys[len(keys)-1], conv)
	}
	return text, toolCalls, res, nil
}

func deltaContainsUserMessage(delta []map[string]interface{}) bool {
	for _, m := range delta {
		role := getStr(m, "role")
		if role == "user" || role == "" {
			return true
		}
	}
	return false
}

// runConversationTurn is the upstream seam used by continuation regression tests.
var runConversationTurn = streamGenerateConv
