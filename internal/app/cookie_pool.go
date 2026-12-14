package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// CookieAccount 是 cookie 池里的一行：一个 Google 登录态账号。
type CookieAccount struct {
	ID         int64  `json:"id"`
	Label      string `json:"label"`
	Cookie     string `json:"cookie"` // 完整串，API 层按需脱敏后再返回
	Status     string `json:"status"`
	Note       string `json:"note"`
	CreatedAt  int64  `json:"created_at"`
	LastUsedAt int64  `json:"last_used_at"`
	LastOkAt   int64  `json:"last_ok_at"`
	LastError  string `json:"last_error"`
	FailCount  int64  `json:"fail_count"`
	ProxyID    int64  `json:"proxy_id"` // 绑定的出口，0 = 还没绑
	// AuthUser 是浏览器里多号登录时的账号序号：同一串 cookie 里登着好几个号，
	// 请求路径带 /u/N 才落到第 N 个号，0 = 默认号（裸路径）。
	AuthUser int `json:"authuser"`
}

// splitCookiePairs 把 "k=v; k=v" 拆成键值对。
//
// 按 ";" 切再逐段 TrimSpace，不按 "; " 切：从 DevTools 复制出来的串不一定带空格，
// 而按 "; " 切的话 "SID=a;SAPISID=b" 会整段当成一个键 —— 于是 extractSAPISID
// 取不到值、不发 Authorization 头、请求被上游当匿名处理，用户毫不知情。
//
// 值里可能含 "="（base64 补位），所以只在第一个等号处切。
func splitCookiePairs(cookie string) [][2]string {
	var out [][2]string
	for _, p := range strings.Split(cookie, ";") {
		p = strings.TrimSpace(p)
		if i := strings.Index(p, "="); i > 0 {
			out = append(out, [2]string{p[:i], p[i+1:]})
		}
	}
	return out
}

// cookieValue 从一整串 cookie 里取指定名字的值，取不到返回空串。
func cookieValue(cookie, name string) string {
	for _, kv := range splitCookiePairs(cookie) {
		if kv[0] == name {
			return kv[1]
		}
	}
	return ""
}

// extractSAPISID 从一整串 cookie 里取 SAPISID 的值，取不到返回空串。
func extractSAPISID(cookie string) string {
	return cookieValue(cookie, "SAPISID")
}

// cookieSubset 只留下指定名字的项，顺序跟原串一致。刷新 1PSIDTS 时不能把整串
// 都带上：多带 Chrome DBSC / 其它主机的 cookie 实测会让 RotateCookies 回 401。
func cookieSubset(cookie string, names []string) string {
	want := make(map[string]bool, len(names))
	for _, n := range names {
		want[n] = true
	}
	var parts []string
	seen := map[string]bool{}
	for _, kv := range splitCookiePairs(cookie) {
		if !want[kv[0]] || kv[1] == "" || seen[kv[0]] {
			continue
		}
		seen[kv[0]] = true
		parts = append(parts, kv[0]+"="+kv[1])
	}
	return strings.Join(parts, "; ")
}

// cookieNames 返回 cookie 串里出现的所有 cookie 名（顺序保留），供 UI 展示。
func cookieNames(cookie string) []string {
	var names []string
	for _, kv := range splitCookiePairs(cookie) {
		names = append(names, kv[0])
	}
	return names
}

func hasCookieName(cookie, name string) bool {
	for _, n := range cookieNames(cookie) {
		if n == name {
			return true
		}
	}
	return false
}

// warnMissingOSID 只记日志不拦。判据（2026-11-21 实测）：去掉 OSID 后 /app 302 到
// ServiceLogin?osid=1，带上就 200。只验过一个号，所以不硬拦，免得挡掉能用的号。
func warnMissingOSID(label, cookie string) {
	if hasCookieName(cookie, "OSID") {
		return
	}
	logf("[cookie] %s 里没有 OSID，gemini.google.com 会跳去登录页；请在 gemini.google.com 页面重新导出", label)
}

// accountAdd 往池里插一条。cookie 必须能取到非空的 SAPISID。
// 这是面板/API 手工添加走的路，用户当场看得到错误提示，拦下来是对的。
//
// 判据是**取不取得到值**，不是"字符串里出没出现过 SAPISID"：后者会把
// 一份没填的逐项模板（键名在、值全空）放进池子，存成一整段 JSON，
// 之后每次轮到它都注定失败。
func accountAdd(label, cookie, note string) (int64, error) {
	c, ok := normalizeCookie(cookie, "手工添加的 cookie")
	if !ok {
		return 0, fmt.Errorf("cookie 解析失败：既不是 \"k=v; k=v\" 串，也不是可识别的 JSON")
	}
	if extractSAPISID(c) == "" {
		return 0, fmt.Errorf("cookie 里没有 SAPISID，多半没复制全（需要 gemini.google.com 下的完整 cookie，至少含 SID / HSID / SSID / APISID / SAPISID / __Secure-1PSID）")
	}
	warnMissingOSID(label, c)
	return accountInsert(label, c, note)
}

// accountAdopt 是启动时导入既有配置专用的：**不做 SAPISID 检查**。
//
// 判据是「升级不能改变用户已有配置的可用性」。缺 SAPISID 的 cookie 在旧版是被
// 原样当 Cookie 头发出去的（只是算不出 SAPISIDHASH 授权头），能不能用由上游说了算 ——
// 不该在升级时被我们新加的校验拦下来，让用户悄无声息地退回匿名。只警告，
// 健康度会在面板上如实体现。
func accountAdopt(label, cookie, note string) (int64, error) {
	cookie, ok := normalizeCookie(cookie, label)
	if !ok {
		return 0, fmt.Errorf("cookie 解析失败")
	}
	if extractSAPISID(cookie) == "" {
		logf("[cookie] %s 里没有 SAPISID，算不出 SAPISIDHASH 授权头，可能只当匿名处理；"+
			"先按原样导入，请到面板核对", label)
	}
	warnMissingOSID(label, cookie)
	return accountInsert(label, cookie, note)
}

func accountInsert(label, cookie, note string) (int64, error) {
	cookie = strings.TrimSpace(cookie)
	if cookie == "" {
		return 0, fmt.Errorf("cookie 不能为空")
	}
	return insertID(
		`INSERT INTO accounts(label, cookie, status, note, created_at) VALUES (?,?,?,?,?)`,
		strings.TrimSpace(label), cookie, "enabled", strings.TrimSpace(note), time.Now().Unix())
}

// accountList 返回池里全部账号，按 id 升序。
func accountList() []CookieAccount {
	rows, err := getDB().Query(
		`SELECT id, label, cookie, status, note, created_at, last_used_at, last_ok_at, last_error, fail_count, proxy_id, authuser
		 FROM accounts ORDER BY id`)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []CookieAccount
	for rows.Next() {
		var a CookieAccount
		if err := rows.Scan(&a.ID, &a.Label, &a.Cookie, &a.Status, &a.Note,
			&a.CreatedAt, &a.LastUsedAt, &a.LastOkAt, &a.LastError, &a.FailCount, &a.ProxyID, &a.AuthUser); err != nil {
			continue
		}
		out = append(out, a)
	}
	return out
}

// accountByID 按 id 取一条，取不到返回 nil。
//
// 轮转会把新 cookie 写回库里，之后要用**库里那份**继续发请求 —— 手上那个
// CookieAccount 是轮转之前的快照，接着用等于把刚刷新的值扔掉。
func accountByID(id int64) *CookieAccount {
	var a CookieAccount
	err := getDB().QueryRow(
		`SELECT id, label, cookie, status, note, created_at, last_used_at, last_ok_at, last_error, fail_count, proxy_id, authuser
		 FROM accounts WHERE id=?`, id).
		Scan(&a.ID, &a.Label, &a.Cookie, &a.Status, &a.Note,
			&a.CreatedAt, &a.LastUsedAt, &a.LastOkAt, &a.LastError, &a.FailCount, &a.ProxyID, &a.AuthUser)
	if err != nil {
		return nil
	}
	return &a
}

// accountDelete 删除一条。
func accountDelete(id int64) error {
	_, err := getDB().Exec(`DELETE FROM accounts WHERE id=?`, id)
	if err == nil {
		resetAccountRotateCooldown(id)
		deleteAccountQuotaSnapshot(id)
		clearAccountDowngrades(id)
		clearAccountThrottle(id)
	}
	return err
}

// accountSetStatus 改状态（enabled / disabled）。
func accountSetStatus(id int64, status string) error {
	if status != "enabled" && status != "disabled" {
		return fmt.Errorf("非法状态 %q", status)
	}
	_, err := getDB().Exec(`UPDATE accounts SET status=? WHERE id=?`, status, id)
	if err == nil && status == "enabled" {
		resetAccountRotateCooldown(id)
	}
	return err
}

// accountUpdateMeta 改 label / note（不动 cookie 本身）。
func accountUpdateMeta(id int64, label, note string) error {
	_, err := getDB().Exec(`UPDATE accounts SET label=?, note=? WHERE id=?`,
		strings.TrimSpace(label), strings.TrimSpace(note), id)
	return err
}

// maxAuthUser 是账号序号上限。Google 一个浏览器最多同时登 10 个号，序号 0..9。
const maxAuthUser = 9

// accountSetAuthUser 改账号序号（/u/N 里的 N）。
func accountSetAuthUser(id int64, n int) error {
	if n < 0 || n > maxAuthUser {
		return fmt.Errorf("账号序号要在 0..%d 之间，收到 %d", maxAuthUser, n)
	}
	_, err := getDB().Exec(`UPDATE accounts SET authuser=? WHERE id=?`, n, id)
	return err
}

// accountCount 返回 (总数, enabled 数)。
func accountCount() (int, int) {
	var total, enabled int
	_ = getDB().QueryRow(`SELECT COUNT(*), SUM(CASE WHEN status='enabled' THEN 1 ELSE 0 END) FROM accounts`).
		Scan(&total, &enabled)
	return total, enabled
}

// kv 里记迁移/播种状态的键。
const (
	kvLegacyCookieDone = "legacy_single_cookie_migrated"
	kvSeededCookieID   = "seeded_cookie_id"
	kvSeededCookieVal  = "seeded_cookie_value"
)

// seedCookiesFromConfig 把启动参数和历史遗留的单 cookie 并进 cookie 池。
//
// cookie 原来也有两个入口：cookie 池，和「设置」页那个池空时才用的单 cookie 输入
// （值存 kv 的 google_cookie，或来自 --cookie-file）。跟静态代理同一个毛病 ——
// 单 cookie 路径返回的账号 ID 是 0，而 markAccountResult 开头就是 id<=0 直接返回，
// 于是**健康度一个字都不写**：fail_count 恒为 0、last_ok_at 恒为空，也没有轮转。
//
//   - kv 里的 google_cookie：一次性迁入，用独立标记记"迁过了"，原值不动
//   - cfg.CookieFile（--cookie-file）：声明式跟随，内容变了替换同一条记录
func seedCookiesFromConfig() {
	migrateLegacyCookie()
	syncSeededCookieFile()
}

// migrateLegacyCookie 一次性把 kv 里遗留的单 cookie 搬进池子。
// 三条保命规则：走 accountAdopt 不做 SAPISID 校验（旧路径不校验，升级不该改变
// 可用性）、入池成功才标记完成、不去动 kv 里原来的值（回滚到旧版仍可用）。
func migrateLegacyCookie() {
	if kvGet(kvLegacyCookieDone) == "1" {
		return
	}
	raw := strings.TrimSpace(kvGet("google_cookie"))
	if raw == "" {
		_ = kvSet(kvLegacyCookieDone, "1")
		return
	}
	cookie, ok := normalizeCookie(raw, "「设置」页的单 cookie")
	if !ok {
		return
	}
	if !poolHasCookie(cookie) {
		if _, err := accountAdopt("原单 cookie", cookie, "从「设置」页迁入"); err != nil {
			logf("[cookie] 「设置」页的单 cookie 迁入池子失败，原值保留、下次启动重试: %v", err)
			return
		}
		logf("[cookie] 「设置」页的单 cookie 已迁入 cookie 池")
	}
	_ = kvSet(kvLegacyCookieDone, "1")
}

// syncSeededCookieFile 让池子里跟着 --cookie-file 走一条记录。
//
// 跟 --proxy 同一套：文件内容变了就撤下旧的那条再建新的，而不是又加一条。
// 按内容去重挡不住这个 —— 定期轮换 cookie.txt 的部署会一次次往池子里堆死 cookie，
// 而它们仍然 enabled，仍然参与轮转，于是每 N 个请求就有一个注定失败。
// 内容没变时完全不碰池子，面板上的增删改停用都以面板为准。
func syncSeededCookieFile() {
	var cur string
	if cfg.CookieFile != "" {
		data, err := os.ReadFile(cfg.CookieFile)
		if err != nil {
			// 读不到就当没配过：宁可保持现状，也不能因为容器少挂一个卷
			// 就把用户在用的 cookie 撤下来。
			logf("[cookie] 读不了 --cookie-file %s，池子保持不变: %v", cfg.CookieFile, err)
			return
		}
		cur = strings.TrimSpace(string(data))
	}
	if cur != "" {
		if c, ok := normalizeCookie(cur, "--cookie-file"); ok {
			cur = c
		} else {
			return
		}
	}

	prev := kvGet(kvSeededCookieVal)
	if cur == prev {
		return
	}
	dropSeededCookie(prev)
	if cur == "" {
		_ = kvSet(kvSeededCookieVal, "")
		_ = kvSet(kvSeededCookieID, "")
		logf("[cookie] --cookie-file 已移除，对应的池子记录一并撤下")
		return
	}
	if poolHasCookie(cur) {
		_ = kvSet(kvSeededCookieVal, cur)
		_ = kvSet(kvSeededCookieID, "")
		return
	}
	id, err := accountAdopt("cookie-file", cur, "来自 --cookie-file")
	if err != nil {
		logf("[cookie] --cookie-file 入池失败: %v", err)
		return
	}
	_ = kvSet(kvSeededCookieVal, cur)
	_ = kvSet(kvSeededCookieID, strconv.FormatInt(id, 10))
	logf("[cookie] --cookie-file 的 cookie 已加入 cookie 池")
}

// dropSeededCookie 撤掉上一次由 --cookie-file 建的那条。
// 只在内容还是我们写进去的那份时才删——用户在面板改过就说明他接管了。
func dropSeededCookie(prevCookie string) {
	idStr := kvGet(kvSeededCookieID)
	if idStr == "" || prevCookie == "" {
		return
	}
	id, err := strconv.ParseInt(idStr, 10, 64)
	if err != nil || id <= 0 {
		return
	}
	for _, a := range accountList() {
		if a.ID == id {
			if a.Cookie == prevCookie {
				if err := accountDelete(id); err != nil {
					logf("[cookie] 撤下旧的 --cookie-file 记录失败: %v", err)
				}
			}
			return
		}
	}
}

// 面板逐项填写模式列出的 cookie，同时也是拼串时的固定顺序。
// 顺序必须确定：同一份 cookie 若因键顺序不同拼出两种串，按内容去重就失效了。
var cookieTemplateOrder = []string{
	"SID", "HSID", "SSID", "APISID", "SAPISID", "__Secure-1PSID", "__Secure-1PSIDTS",
	"OSID",
}

// normalizeCookie 把各种输入形态归一化成池子要的裸 "k=v; k=v" 串。
//
// 吃这几种：
//   - 裸串，原样返回
//   - 旧单 cookie 路径的 {"cookie":"k=v; k=v","sapisid":"..."}
//   - 名字→值的对象 {"SID":"a","SAPISID":"b",...}
//   - 浏览器扩展导出的数组 [{"name":"SID","value":"a","domain":".google.com"},...]
//     以及 Playwright storageState {"cookies":[...]}，按 domain 过滤到 gemini.google.com
//
// 不归一化的话池子里会存进一整段 JSON，SAPISID 提取和后续请求全错。
func normalizeCookie(raw, who string) (string, bool) {
	raw = strings.TrimSpace(raw)
	if strings.HasPrefix(raw, "[") {
		var arr []cookieJSONEntry
		if err := json.Unmarshal([]byte(raw), &arr); err != nil {
			logf("[cookie] %s 是 JSON 数组但解析失败，跳过: %v", who, err)
			return "", false
		}
		return joinCookieEntries(arr, who)
	}
	if !strings.HasPrefix(raw, "{") {
		return raw, true
	}
	var m map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		logf("[cookie] %s 是 JSON 但解析失败，跳过: %v", who, err)
		return "", false
	}
	// Playwright / Puppeteer 的 storageState：{"cookies":[{name,value,domain}...], "origins":[...]}
	if _, ok := m["cookies"].([]interface{}); ok {
		var st struct {
			Cookies []cookieJSONEntry `json:"cookies"`
		}
		if err := json.Unmarshal([]byte(raw), &st); err != nil {
			logf("[cookie] %s 的 cookies 数组解析失败，跳过: %v", who, err)
			return "", false
		}
		return joinCookieEntries(st.Cookies, who)
	}
	if c, ok := m["cookie"].(string); ok && strings.TrimSpace(c) != "" {
		return strings.TrimSpace(c), true
	}

	str := func(k string) string {
		s, _ := m[k].(string)
		return strings.TrimSpace(s)
	}
	var parts []string
	inTemplate := map[string]bool{}
	for _, k := range cookieTemplateOrder {
		inTemplate[k] = true
		if v := str(k); v != "" {
			parts = append(parts, k+"="+v)
		}
	}
	// 用户从 DevTools 多复制几项进来不能丢，附在模板字段后面按名字排序
	var extra []string
	for k := range m {
		if !inTemplate[k] && k != "sapisid" && str(k) != "" {
			extra = append(extra, k)
		}
	}
	sort.Strings(extra)
	for _, k := range extra {
		parts = append(parts, k+"="+str(k))
	}
	if len(parts) == 0 {
		logf("[cookie] %s 是 JSON 但一项非空值都没有，跳过", who)
		return "", false
	}
	return strings.Join(parts, "; "), true
}

// cookieJSONEntry 是浏览器扩展（Cookie-Editor / EditThisCookie / Get cookies.txt 的 JSON 版）
// 和 Playwright storageState 导出的单条 cookie。只用得到这三个字段。
type cookieJSONEntry struct {
	Name   string `json:"name"`
	Value  string `json:"value"`
	Domain string `json:"domain"`
}

// cookieTargetHost 是这些 cookie 最终要发往的主机，用来按 domain 过滤导出文件。
const cookieTargetHost = "gemini.google.com"

// cookieDomainMatches 按 RFC 6265 的 domain-match 规则判断这条 cookie 浏览器会不会发给
// gemini.google.com。导出"全部 cookie"时会混进 youtube.com、accounts.google.com 之类的，
// 那些不该进串里——尤其 accounts.google.com 也有一个 OSID，混进来会顶掉真正的那个。
// domain 为空（有些导出不带）就当匹配。
func cookieDomainMatches(domain string) bool {
	d := strings.ToLower(strings.TrimPrefix(strings.TrimSpace(domain), "."))
	if d == "" {
		return true
	}
	return d == cookieTargetHost || strings.HasSuffix(cookieTargetHost, "."+d)
}

// joinCookieEntries 把导出的 cookie 数组拼成 "k=v; k=v"。保留导出里的原始顺序（接近浏览器
// 实际发送的顺序）；同名的按 domain 更具体的那条为准——host-only 的 gemini.google.com
// 优先于 .google.com。
func joinCookieEntries(arr []cookieJSONEntry, who string) (string, bool) {
	type kept struct {
		value  string
		domLen int
	}
	var order []string
	byName := map[string]kept{}
	for _, e := range arr {
		name := strings.TrimSpace(e.Name)
		val := strings.TrimSpace(e.Value)
		if name == "" || val == "" || !cookieDomainMatches(e.Domain) {
			continue
		}
		dl := len(strings.TrimPrefix(strings.TrimSpace(e.Domain), "."))
		if prev, ok := byName[name]; ok {
			if dl > prev.domLen {
				byName[name] = kept{val, dl}
			}
			continue
		}
		order = append(order, name)
		byName[name] = kept{val, dl}
	}
	if len(order) == 0 {
		logf("[cookie] %s 是 cookie 数组但没有发往 %s 的有效项，跳过", who, cookieTargetHost)
		return "", false
	}
	parts := make([]string, 0, len(order))
	for _, n := range order {
		parts = append(parts, n+"="+byName[n].value)
	}
	return strings.Join(parts, "; "), true
}

func poolHasCookie(cookie string) bool {
	for _, a := range accountList() {
		if a.Cookie == cookie {
			return true
		}
	}
	return false
}

// pickMu 把「SELECT 最久未用的号 + UPDATE 标记它刚用过」串成原子操作。
// 不加锁时两个并发请求会 SELECT 到同一个"最久未用"的号、各自 UPDATE，于是同一瞬间
// 双双用它，轮转形同虚设（CLAUDE.md 记的已知缺陷）。本进程内一把锁就够——限流器、
// 轮转调度、代理池都是进程内状态，这个反代天生单实例，不存在跨进程并发挑号；也就
// 不必为此上跨方言的事务/行锁（sqlite 无 FOR UPDATE、mysql 无 RETURNING，那条路
// 全是方言分支）。挑号只是一次极快的 SELECT+UPDATE，串行化的争用可忽略。
var pickMu sync.Mutex

// pickCookieAccount 从池里挑一个 enabled 账号，按 last_used_at 最久优先，
// 挑中后立刻把 last_used_at 记为现在（下次轮到别人）。池空返回 (nil,false)。
func pickCookieAccount() (*CookieAccount, bool) {
	return pickCookieAccountExcept(nil)
}

// touchAccountLastUsed 在多轮续接实际发起请求时同步刷新 last_used_at，
// 避免刚连续承接几十轮重会话的账号在挑号器眼里仍显得"最久未用"。
func touchAccountLastUsed(id int64) {
	if id <= 0 {
		return
	}
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, time.Now().Unix(), id)
}

// pickCookieAccountExcept 从池里挑一个 enabled 账号并跳过 skip。
//
// 调度优先级（保证确定性、无传递性缺陷）：
//  1. 健康度：fail_count 最小的排前面（好号永远优先于鉴权失败中的坏号）；
//  2. 额度分桶：未耗尽且周余量正常（或尚无额度缓存） > 未耗尽但周余量低（<5%） > 已耗尽；
//  3. 水位拉平 + 防扎堆两步法：
//     - 先找出同分桶内有 5h 缓存账号的最大有效剩余 credits (maxRem) 与比例 (maxPct)；
//     - 凡与最优号差距在 15% 容差带内（或无缓存）的账号进入第一梯队；
//     - 在第一梯队内按真实 last_used_at ASC, id ASC 选最近最不活跃的号；
//  4. 选中后立即更新 last_used_at 并在内存里乐观预扣一小笔估算 credits，
//     避免 5 分钟缓存刷新窗内突发多个新会话扎堆打在同一个号上。
func pickCookieAccountExcept(skip map[int64]bool) (*CookieAccount, bool) {
	pickMu.Lock()
	defer pickMu.Unlock()
	rows, err := getDB().Query(
		`SELECT id, label, cookie, status, note, created_at, last_used_at, last_ok_at, last_error, fail_count, proxy_id, authuser
		 FROM accounts WHERE status='enabled' ORDER BY fail_count ASC, last_used_at ASC, id ASC`)
	if err != nil {
		return nil, false
	}
	defer rows.Close()

	var cands []CookieAccount
	for rows.Next() {
		var a CookieAccount
		if err := rows.Scan(&a.ID, &a.Label, &a.Cookie, &a.Status, &a.Note,
			&a.CreatedAt, &a.LastUsedAt, &a.LastOkAt, &a.LastError, &a.FailCount, &a.ProxyID, &a.AuthUser); err != nil {
			continue
		}
		if skip[a.ID] {
			continue
		}
		cands = append(cands, a)
	}
	if len(cands) == 0 {
		return nil, false
	}

	chosen := selectBestAccountCandidate(cands, time.Now())
	_, _ = getDB().Exec(`UPDATE accounts SET last_used_at=? WHERE id=?`, time.Now().Unix(), chosen.ID)
	noteAccountQuotaSpend(chosen.ID, quotaOptimisticNewConv)
	return &chosen, true
}

const (
	throttle1095BaseCooldown = 2 * time.Minute
	throttle1095MaxCooldown  = 8 * time.Minute
	throttleStreakDecay      = 30 * time.Minute
)

type throttleState struct {
	until  time.Time
	streak int
	lastAt time.Time
}

var (
	throttleMu    sync.Mutex
	throttleUntil = map[int64]*throttleState{}
)

// markAccountThrottled 标记账号因上游 1095（BAS_THROTTLE_OVER_LIMIT）进入阶梯限流短冷却（2m -> 4m -> 8m）。
// 成功完成一次上游请求或超过 30 分钟未再限流时，连续计数自动清零。
func markAccountThrottled(accountID int64) time.Duration {
	if accountID <= 0 {
		return 0
	}
	now := time.Now()
	throttleMu.Lock()
	defer throttleMu.Unlock()
	st := throttleUntil[accountID]
	if st == nil {
		st = &throttleState{}
		throttleUntil[accountID] = st
	}
	if !st.lastAt.IsZero() && now.Sub(st.lastAt) > throttleStreakDecay {
		st.streak = 0
	}
	st.streak++
	if st.streak > 3 {
		st.streak = 3
	}
	dur := throttle1095BaseCooldown << (st.streak - 1)
	if dur > throttle1095MaxCooldown {
		dur = throttle1095MaxCooldown
	}
	until := now.Add(dur)
	if until.After(st.until) {
		st.until = until
	}
	st.lastAt = now
	return dur
}

// noteAccountThrottleRecovered 在账号成功完成一次上游生成后立即清零 1095 冷却与连续计数。
func noteAccountThrottleRecovered(accountID int64) {
	if accountID <= 0 {
		return
	}
	throttleMu.Lock()
	delete(throttleUntil, accountID)
	throttleMu.Unlock()
}

func accountThrottleUntil(accountID int64, now time.Time) time.Time {
	if accountID <= 0 {
		return time.Time{}
	}
	throttleMu.Lock()
	defer throttleMu.Unlock()
	st, ok := throttleUntil[accountID]
	if !ok || st == nil {
		return time.Time{}
	}
	if !st.until.After(now) {
		if !st.lastAt.IsZero() && now.Sub(st.lastAt) > throttleStreakDecay {
			delete(throttleUntil, accountID)
		}
		return time.Time{}
	}
	return st.until
}

func clearAccountThrottle(accountID int64) {
	if accountID <= 0 {
		return
	}
	throttleMu.Lock()
	delete(throttleUntil, accountID)
	throttleMu.Unlock()
}

func clearAccountThrottles() {
	throttleMu.Lock()
	throttleUntil = map[int64]*throttleState{}
	throttleMu.Unlock()
}

// hasUnthrottledAccountExcept 只读判断池中是否还有除 excludeID 以外、启用且未处于 1095 限流冷却的账号。
func hasUnthrottledAccountExcept(excludeID int64) bool {
	if excludeID <= 0 {
		return hasUnthrottledAccountExceptMap(nil)
	}
	return hasUnthrottledAccountExceptMap(map[int64]bool{excludeID: true})
}

func cloneIDSet(src map[int64]bool) map[int64]bool {
	out := make(map[int64]bool, len(src))
	for id := range src {
		out[id] = true
	}
	return out
}

// effectiveCoolingForModel 返回按当前 strict_model 模式应避开的降级冷却集合。
// auto 模式下若除 hardExclude 外的启用账号已全部处于降级冷却，则整体放开冷却集合（与 pickAccountForModel 一致）；
// 只要还存在未硬排除且未降级的启用号，就继续避开降级冷却号，防止 1095 切号误切到已耗尽号。
func effectiveCoolingForModel(accts []CookieAccount, mc ModelConfig, hardExclude map[int64]bool) map[int64]bool {
	mode := effectiveStrictModelMode(rtCfg())
	if mode == strictModeOff || mc.Upstream == "" {
		return nil
	}
	cooling, _ := coolingAccounts(mc)
	if len(cooling) == 0 {
		return nil
	}
	if mode == strictModeAuto {
		hasAnyNonCooling := false
		for _, a := range accts {
			if a.Status == "enabled" && !hardExclude[a.ID] && !cooling[a.ID] {
				hasAnyNonCooling = true
				break
			}
		}
		if !hasAnyNonCooling {
			return nil
		}
	}
	return cooling
}

func eligibleAccountCountForModel(mc ModelConfig, skip, hardExclude map[int64]bool) int {
	accts := accountList()
	cooling := effectiveCoolingForModel(accts, mc, hardExclude)
	n := 0
	for _, a := range accts {
		if a.Status != "enabled" || skip[a.ID] || cooling[a.ID] {
			continue
		}
		n++
	}
	return n
}

func hasEligibleAccountForModel(mc ModelConfig, skip, hardExclude map[int64]bool) bool {
	return eligibleAccountCountForModel(mc, skip, hardExclude) > 0
}

func hasUnthrottledAccountForModel(mc ModelConfig, skip, hardExclude map[int64]bool) bool {
	accts := accountList()
	cooling := effectiveCoolingForModel(accts, mc, hardExclude)
	now := time.Now()
	for _, a := range accts {
		if a.Status != "enabled" || skip[a.ID] || cooling[a.ID] {
			continue
		}
		if accountThrottleUntil(a.ID, now).IsZero() {
			return true
		}
	}
	return false
}

func hasUnthrottledAccountExceptMap(skip map[int64]bool) bool {
	now := time.Now()
	for _, a := range accountList() {
		if a.Status != "enabled" || skip[a.ID] {
			continue
		}
		if accountThrottleUntil(a.ID, now).IsZero() {
			return true
		}
	}
	return false
}

func selectBestAccountCandidate(cands []CookieAccount, now time.Time) CookieAccount {
	// 1. 仅保留 fail_count 最小的一批（rows 已按 fail_count ASC 排序）
	minFail := cands[0].FailCount
	var healthy []CookieAccount
	for _, a := range cands {
		if a.FailCount == minFail {
			healthy = append(healthy, a)
		}
	}

	// 1.5 优先避开处于 1095 限流短冷却的账号（全员冷却时自动兜底不死锁）
	var unthrottled []CookieAccount
	for _, a := range healthy {
		if accountThrottleUntil(a.ID, now).IsZero() {
			unthrottled = append(unthrottled, a)
		}
	}
	if len(unthrottled) > 0 {
		healthy = unthrottled
	}

	// 2. 按额度健康度分 3 档：0=正常/无缓存，1=周余量<5%，2=已耗尽
	type scored struct {
		acct    CookieAccount
		tier    int
		has5h   bool
		rem5h   float64
		full5h  float64
		ratio5h float64
	}
	bestTier := 3
	items := make([]scored, 0, len(healthy))
	for _, a := range healthy {
		snap := getAccountQuotaSnapshot(a.ID)
		sc := scored{acct: a, tier: 0}
		if snap != nil {
			rem5h, full5h, ratio5h, exh5h, ok5h := snap.effectiveFiveHour(now)
			_, _, ratioW, exhW, okW := snap.effectiveWeekly(now)
			sc.has5h, sc.rem5h, sc.full5h, sc.ratio5h = ok5h, rem5h, full5h, ratio5h
			switch {
			case (ok5h && exh5h) || (okW && exhW):
				sc.tier = 2
			case okW && ratioW < quotaWeeklyLowRatio:
				sc.tier = 1
			default:
				sc.tier = 0
			}
		}
		if sc.tier < bestTier {
			bestTier = sc.tier
		}
		items = append(items, sc)
	}

	// 3. 在最佳分桶内按单一明确标尺构建 15% 容差带第一梯队，避免跨账号混比 maxRem/maxRatio 导致空集塌缩：
	//    - 若存在已知 full > 0 的账号，以有效剩余 credits (rem5h) 为单一主标尺，
	//      容差带为 maxRem - it.rem5h <= maxFull * 15%（同档位等价于比例差 ≤15%，混档位优先大池子且 maxRem 账号必入梯队）；
	//    - 若全部账号都缺 full 字段，回退以 ratio5h 为单一标尺（maxRatio - it.ratio5h <= 15%）。
	var maxRem, maxFull, maxRatio float64
	hasAny5h := false
	for _, it := range items {
		if it.tier != bestTier || !it.has5h {
			continue
		}
		hasAny5h = true
		if it.rem5h > maxRem {
			maxRem = it.rem5h
		}
		if it.full5h > maxFull {
			maxFull = it.full5h
		}
		if it.ratio5h > maxRatio {
			maxRatio = it.ratio5h
		}
	}

	var top []CookieAccount
	for _, it := range items {
		if it.tier != bestTier {
			continue
		}
		if !hasAny5h || !it.has5h {
			top = append(top, it.acct)
			continue
		}
		if maxFull > 0 {
			if maxRem-it.rem5h <= maxFull*quotaScheduleBandRatio {
				top = append(top, it.acct)
			}
		} else if maxRatio-it.ratio5h <= quotaScheduleBandRatio {
			top = append(top, it.acct)
		}
	}
	if len(top) == 0 {
		for _, it := range items {
			if it.tier == bestTier {
				top = append(top, it.acct)
			}
		}
	}

	// 4. 第一梯队内按 last_used_at ASC, id ASC 挑最久未用（防并发扎堆）
	best := top[0]
	for _, a := range top[1:] {
		if a.LastUsedAt < best.LastUsedAt || (a.LastUsedAt == best.LastUsedAt && a.ID < best.ID) {
			best = a
		}
	}
	return best
}

// markCookieByStatus 按上游返回回写 cookie 健康度。
//
// 只把明确的鉴权失败（401/403）算作 cookie 的错。网络错误、代理失败、302 → sorry
// （IP 被 Google 拦）一律不计——实测住宅代理出口退化率高达 75%，把这些算进
// fail_count 会让它变成代理噪音，好 cookie 会被误伤成"失败最多"。
//
// statusCode 为 0 表示压根没拿到响应（网络层失败）。
func markCookieByStatus(id int64, statusCode int, errStr string) {
	switch {
	case statusCode == 200:
		markAccountResult(id, true, "")
	case statusCode == 401 || statusCode == 403:
		markAccountResult(id, false, errStr)
	default:
		// 其余情况责任不在 cookie，不动它的健康度
	}
}

// markAccountResult 请求结束后回写结果：成功清零 fail_count 并记 last_ok_at；
// 失败累加 fail_count 并记 last_error。
//
// 注意 last_ok_at 的语义是"这个 cookie 参与的请求成功过"，**不等于"cookie 仍然
// 有效"**：cookie 过期后 Gemini 不报错，只是把你当匿名用户，纯文本请求照样 200。
// 要真正验有效性，最省事的判据是请求 gemini-4-hydrogen：cookie 有效时服务端回报
// "4 Hydrogen"，失效时静默降级成 3.5 Flash-Lite。（xsrf.go 取 token 时
// 若页面里没有 SNlM0e，也会当场判定 cookie 失效。）
func markAccountResult(id int64, ok bool, errStr string) {
	if id <= 0 {
		return
	}
	if ok {
		_, _ = getDB().Exec(
			`UPDATE accounts SET last_ok_at=?, fail_count=0, last_error='' WHERE id=?`,
			time.Now().Unix(), id)
		return
	}
	_, _ = getDB().Exec(
		`UPDATE accounts SET fail_count=fail_count+1, last_error=? WHERE id=?`,
		truncate(errStr, 200), id)
	autoDisableIfDead(id)
}

// maxCookieAuthFailures 是连续几次鉴权失败之后自动停用账号。
//
// 只有 401/403 会累加 fail_count（见 markCookieByStatus），网络错误和被 Google 拦
// 都不算，所以连着 3 次基本等于 cookie 真的没了。取 3 不取 1：偶发的 XSRF 页面抖动
// 也会走到这条路上，一次就停用会误伤。
const maxCookieAuthFailures = 3

// autoDisableIfDead 把连续失败到头的账号停用。
//
// 为什么要自动停：挑号是 `ORDER BY fail_count ASC` ——坏号排在最后，但**池子里只剩
// 坏号时它照样会被选中**，于是每个请求都要把它试一遍才轮到报错。而 fail_count 只有
// 成功才清零，死号永远不会自己好，等于让每个请求都为它付一次 XSRF 往返。
//
// 停用而不是删除：cookie 是用户导入的数据，判断可能出错（比如出口连续被拦也可能
// 表现成鉴权失败），留着让用户在面板上看到并自己决定。
func autoDisableIfDead(id int64) {
	var fails int64
	var status string
	err := getDB().QueryRow(`SELECT fail_count, status FROM accounts WHERE id=?`, id).
		Scan(&fails, &status)
	if err != nil || status != "enabled" || fails < maxCookieAuthFailures {
		return
	}
	if _, err := getDB().Exec(
		`UPDATE accounts SET status='disabled' WHERE id=? AND status='enabled'`, id); err == nil {
		logf("[cookie] 账号 #%d 连续 %d 次鉴权失败，已自动停用", id, fails)
	}
}

// CookieCheck 是一次 cookie 有效性检测的结果。
type CookieCheck struct {
	OK        bool   `json:"ok"`
	Detail    string `json:"detail"`
	ProxyName string `json:"proxy_name"`
	TookMs    int64  `json:"took_ms"`
}

// checkAccountCookie 判断一条 cookie 还有没有登录态。
//
// 判据是 /app 页面里有没有 SNlM0e：cookie 失效时 Gemini 不报错，只是把你当匿名
// 用户，纯文本请求照样 200 —— 所以不能拿"请求成功"当有效性判据。这个页面没有
// SNlM0e 就说明服务端没认这个登录态。
//
// 只抓页面，不发对话，不消耗生成配额。
func checkAccountCookie(a CookieAccount) CookieCheck {
	t0 := time.Now()
	picked, ok, err := acquireSlot(a.ProxyID)
	if !ok {
		return CookieCheck{Detail: "拿不到出口：" + err.Error()}
	}
	defer releaseSlot(picked.ID)
	proxyURL := picked.URL
	name := picked.Name
	if name == "" {
		name = "直连"
	}

	// 先作废缓存，否则可能拿到几分钟前的旧结论，检测就没意义了
	invalidateXSRF(a.Cookie)
	_, err = getXSRF(a.Cookie, a.AuthUser, proxyURL)
	took := time.Since(t0).Milliseconds()
	if err != nil {
		// 断网、被拦这类不是 cookie 的错，不动健康度（也不算成功）
		if xsrfErrBlamesCookie(err) {
			markAccountResult(a.ID, false, err.Error())
		}
		return CookieCheck{Detail: explainCookieFailure(err), ProxyName: name, TookMs: took}
	}
	markAccountResult(a.ID, true, "")
	detail := "登录态有效"
	if extractSAPISID(a.Cookie) == "" {
		detail += "，但缺 SAPISID（算不出授权头，部分接口会被当匿名）"
	}
	return CookieCheck{OK: true, Detail: detail, ProxyName: name, TookMs: took}
}

// explainCookieFailure 把底层错误翻成运维看得懂的结论。
func explainCookieFailure(err error) string {
	var se *appPageStatusError
	if errors.As(err, &se) && isAuthUserFallbackRedirect(se) {
		return fmt.Sprintf("cookie 已失效或 authuser=%d 账号不在当前登录态中（/u/%d/app 被重定向回 /app）", se.AuthUser, se.AuthUser)
	}
	msg := err.Error()
	switch {
	case strings.Contains(msg, "no SNlM0e"):
		return "cookie 已失效：页面能打开但没有登录态，请求会被当匿名处理"
	// sorry 要排在 302 前面：跳 /sorry 也是 302，那是出口被拦不是 cookie 失效
	case strings.Contains(msg, "HTTP 429"), strings.Contains(msg, "sorry"):
		return "出口被上游限流，换个代理再试（不是 cookie 的问题）"
	case strings.Contains(msg, "缺 OSID"):
		return "cookie 缺 OSID：gemini.google.com 现在要求这一项，请在 gemini.google.com 页面重新导出"
	case strings.Contains(msg, "HTTP 302"):
		return "cookie 无效：被重定向到登录页"
	default:
		return "检测失败：" + msg
	}
}

// bindAccountProxy 记住这个账号这次用的出口，下次优先复用。
func bindAccountProxy(accountID, proxyID int64) {
	if accountID <= 0 {
		return
	}
	_, _ = getDB().Exec(`UPDATE accounts SET proxy_id=? WHERE id=?`, proxyID, accountID)
}

// accountDisplayName 面板/记录里显示的账号名，没填标签就用 #id。
func accountDisplayName(a *CookieAccount) string {
	if a.Label != "" {
		return a.Label
	}
	return fmt.Sprintf("#%d", a.ID)
}

// mergeSetCookie 把响应下发的 Set-Cookie 合并进现有 cookie 串。
//
// 服务端几乎每个响应都在刷新 SIDCC / __Secure-1PSIDCC / __Secure-3PSIDCC
// （2 小时抓包里 batchexecute 就刷了 468 次），浏览器收下再带回去。一直发旧值的
// 客户端会被判定为过期会话 —— 实测不合并的号活一两小时就失效。
//
// 顺序保持原样、新键追加在后：cookie 顺序本身不影响语义，但保持稳定能让
// poolHasCookie 那类按内容比对的地方不至于每次都认成新值。
func mergeSetCookie(cookie string, setCookie []string) string {
	if len(setCookie) == 0 {
		return cookie
	}
	updates := map[string]string{}
	for _, sc := range setCookie {
		first := strings.TrimSpace(strings.SplitN(sc, ";", 2)[0])
		i := strings.Index(first, "=")
		if i <= 0 {
			continue
		}
		name, val := first[:i], first[i+1:]
		// 删除指令（过期时间在过去 + 空值）不能当成新值写进去
		if val == "" && strings.Contains(strings.ToLower(sc), "expires=thu, 01 jan 1970") {
			continue
		}
		updates[name] = val
	}
	if len(updates) == 0 {
		return cookie
	}
	var parts []string
	seen := map[string]bool{}
	for _, kv := range splitCookiePairs(cookie) {
		seen[kv[0]] = true
		if v, ok := updates[kv[0]]; ok {
			parts = append(parts, kv[0]+"="+v)
			continue
		}
		parts = append(parts, kv[0]+"="+kv[1])
	}
	for name, val := range updates {
		if !seen[name] {
			parts = append(parts, name+"="+val)
		}
	}
	return strings.Join(parts, "; ")
}

// cookieIdentity 取能代表"这是哪个账号"的那几项。
//
// SAPISID 用来算授权头、__Secure-1PSID 是会话主键，两者都不随刷新变化（2 小时
// 抓包里 0 次变动，变的只有 *SIDCC 和 *SIDTS 那两族）。所以它们变了就说明这份
// cookie 已经不是原来那个账号了。
func cookieIdentity(cookie string) string {
	var sapisid, psid string
	for _, kv := range splitCookiePairs(cookie) {
		switch kv[0] {
		case "SAPISID":
			sapisid = kv[1]
		case "__Secure-1PSID":
			psid = kv[1]
		}
	}
	return sapisid + "|" + psid
}

// updateAccountCookie 把刷新后的 cookie 写回账号。
//
// 写之前先比对身份：合并 Set-Cookie 时上游理论上可以把整套会话换掉（比如响应里
// 带了另一个账号的 SID），照单全收就等于把 A 号的凭据写进 B 号那一行。之后这个号
// 在面板上显示的还是原来的标签，实际发出去的却是别人的会话，而且**完全静默**。
// 身份对不上就不写，宁可让这次刷新白费。
func updateAccountCookie(id int64, cookie string) {
	if id <= 0 || cookie == "" {
		return
	}
	var cur string
	if err := getDB().QueryRow(`SELECT cookie FROM accounts WHERE id=?`, id).Scan(&cur); err == nil {
		if got, want := cookieIdentity(cookie), cookieIdentity(cur); got != want {
			logf("[cookie] 账号 #%d 的刷新结果身份对不上，已丢弃不写回", id)
			return
		}
	}
	_, _ = getDB().Exec(`UPDATE accounts SET cookie=? WHERE id=?`, cookie, id)
}

// isAuthUserFallbackRedirect 判断多号登录路径 /u/N/app（N>0）被 Google 302 踢回
// 默认/匿名 /app 首页：这只会在 cookie 整体失效或序号 N 不存在时发生。
func isAuthUserFallbackRedirect(se *appPageStatusError) bool {
	if se == nil || se.AuthUser <= 0 || se.Status < 300 || se.Status >= 400 {
		return false
	}
	loc := strings.TrimRight(strings.ToLower(se.Location), "/")
	switch loc {
	case "gemini.google.com/app", "gemini.google.com/u/0/app", "gemini.google.com/u/0", "/app", "/u/0/app", "/u/0":
		return true
	default:
		return false
	}
}

// xsrfErrBlamesCookie 判断取 XSRF（抓 /app）失败是不是 cookie 的错。
//
// 只有这几种算：页面打开了但没有 SNlM0e（被当匿名）、401/403、3xx 跳到
// accounts.google.com（登录页）、或 authuser>0 的 /u/N/app 被 3xx 踢回 /app。
// 网络层错误（EOF、超时、代理连不上）、跳 /sorry、429、5xx 都是出口或上游的问题，
// 算进 fail_count 会让好号在断网或代理抖动时连续 3 次被自动停用。
func xsrfErrBlamesCookie(err error) bool {
	if err == nil {
		return false
	}
	if strings.Contains(err.Error(), "no SNlM0e") {
		return true
	}
	var se *appPageStatusError
	if !errors.As(err, &se) {
		return false
	}
	switch {
	case se.Status == 401 || se.Status == 403:
		return true
	case se.Status >= 300 && se.Status < 400:
		return strings.HasPrefix(se.Location, "accounts.google.com") || isAuthUserFallbackRedirect(se)
	}
	return false
}

// accountSyncResult 是 accountSync 的结果：动作是 added / updated / unchanged。
type accountSyncResult struct {
	ID     int64  `json:"id"`
	Action string `json:"action"`
}

// accountSync 是浏览器扩展定时推 cookie 用的「有就更新、没有就新建」。
//
// 找哪一行，按顺序：
//  1. 同一会话（cookieIdentity：SAPISID + __Secure-1PSID）且同一账号序号 —— 正常的定时刷新
//  2. 同标签（不分大小写、非空）且同一账号序号 —— 用户重新登录过，会话换了但还是这个号
//  3. 都没有就新建
//
// 账号序号必须一起比：同一串 cookie 可以按不同 /u/N 导入成几个号（见面板说明），
// 只比会话会把 /u/1 的刷新写进 /u/0 那行。
//
// 写入时清掉失败计数。被**自动停用**的号（fail_count 到了阈值）一并重新启用——
// 它停用的原因就是 cookie 失效，现在换了新的；用户手动停用的（fail_count 没到阈值）不动。
func accountSync(label string, authuser int, cookie string) (accountSyncResult, error) {
	if authuser < 0 || authuser > maxAuthUser {
		return accountSyncResult{}, fmt.Errorf("账号序号要在 0..%d 之间", maxAuthUser)
	}
	c, ok := normalizeCookie(cookie, "扩展推送的 cookie")
	if !ok {
		return accountSyncResult{}, fmt.Errorf("cookie 解析失败：既不是 \"k=v; k=v\" 串，也不是可识别的 JSON")
	}
	if extractSAPISID(c) == "" {
		return accountSyncResult{}, fmt.Errorf("cookie 里没有 SAPISID，浏览器可能没登录 Google")
	}
	label = strings.TrimSpace(label)
	warnMissingOSID(label, c)

	accts := accountList()
	var hit *CookieAccount
	ident := cookieIdentity(c)
	for i := range accts {
		if accts[i].AuthUser == authuser && cookieIdentity(accts[i].Cookie) == ident {
			hit = &accts[i]
			break
		}
	}
	if hit == nil && label != "" {
		for i := range accts {
			if accts[i].AuthUser == authuser && strings.EqualFold(strings.TrimSpace(accts[i].Label), label) {
				hit = &accts[i]
				break
			}
		}
	}

	if hit == nil {
		id, err := accountInsert(label, c, "由浏览器扩展同步")
		if err != nil {
			return accountSyncResult{}, err
		}
		if authuser != 0 {
			if err := accountSetAuthUser(id, authuser); err != nil {
				return accountSyncResult{}, err
			}
		}
		noteExtensionSync(id)
		return accountSyncResult{ID: id, Action: "added"}, nil
	}

	if hit.Cookie == c && hit.FailCount == 0 {
		noteExtensionSync(hit.ID)
		return accountSyncResult{ID: hit.ID, Action: "unchanged"}, nil
	}
	reenable := hit.Status == "disabled" && hit.FailCount >= maxCookieAuthFailures
	status := hit.Status
	if reenable {
		status = "enabled"
	}
	if _, err := getDB().Exec(
		`UPDATE accounts SET cookie=?, fail_count=0, last_error='', status=? WHERE id=?`,
		c, status, hit.ID); err != nil {
		return accountSyncResult{}, err
	}
	invalidateXSRF(hit.Cookie)
	resetAccountRotateCooldown(hit.ID)
	noteExtensionSync(hit.ID)
	if reenable {
		logf("[cookie] 账号 #%d 收到新 cookie，已从自动停用中恢复", hit.ID)
	}
	return accountSyncResult{ID: hit.ID, Action: "updated"}, nil
}
