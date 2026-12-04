# 维护手册 · 用 Git 与 DSH 护持本节点

本手册写给仓库维护者本人。以前靠网页手动改文件，现在改为「本地改 → 提交 → 推送」，由 DSH 执行具体操作。

## 一、现在的状态

- 本目录已初始化为 Git 仓库，远程 `origin` 指向 `git@github.com:Field-Civilization/Field-Civilization-Hub.git`。
- 提交身份已写入本仓库的 `.git/config`；推送认证使用 `%USERPROFILE%\.ssh\id_ed25519_github`。
- 网络受限：`github.com` 的 HTTPS（443）不可用，只有 SSH 可用，因此远程地址必须是 `git@github.com:...` 形式。

## 二、日常改一篇文档

1. 对 DSH 说清楚「改哪个文件、改哪一段、改成什么」，例如：
   > 把 docs/merit_reflux_protocol.md 的实施路线图第 2 条改成……
2. DSH 改完会执行 `git status` 与 `git diff`，你看一眼差异是否就是要的。
3. 确认后提交并推送（也可以让 DSH 代做）：
   ```powershell
   git add -A
   git commit -m "[docs] 说明这次改了什么"
   git push
   ```
4. 刷新 GitHub 页面，改动即已公开。

## 三、提交信息怎么写

| 类型 | 用在 |
|------|------|
| `[docs]` | 文档内容修订、错别字、链接 |
| `[proposal]` | 新增提案、草案 |
| `[勘验]` | 采纳的勘验、批评回应 |
| `[code]` | 脚本、配置、以后若有代码 |
| `[fix]` | 修正错误（错链、事实错误） |
| `[chore]` | 仓库维护（gitignore、目录整理） |

例：`[docs] 白皮书新增「护法三要」一节`

## 四、改坏了怎么退回

```powershell
git restore README.md              # 丢弃某个文件未提交的修改
git reset --soft HEAD~1            # 撤销最近一次提交，改动仍留在工作区
git revert <提交号>                # 已推送的错误提交：生成一个反向提交
git show <提交号>:docs/xxx.md      # 查看历史版本内容
```

恢复误删文件：`git checkout <提交号> -- docs/xxx.md`

## 五、分支与外部贡献

- 小改动（改错字、补一段）直接提交到 `main`。
- 结构性改动（换目录、改公约）建议开分支并走 Pull Request，留出讨论与公示时间。
- 外部贡献者按 [贡献指南](/CONTRIBUTING.md) 走 Fork → 分支 → PR；合并后记得在 `community/merit_ledger.csv` 登记慧光值。

## 六、发版

重大改版时同步三处：文档首行版本号、README 表格、Git 标签。

```powershell
git tag -a v1.1 -m "白皮书 v1.1：新增护法三要"
git push origin v1.1
```

## 七、常见问题

- **push 报 `Permission denied (publickey)`**：`%USERPROFILE%\.ssh\id_ed25519_github.pub` 未添加到 GitHub 账号（Settings → SSH and GPG keys）。
- **push 报连不上 / 卡住**：确认走的是 SSH 地址；HTTPS 在本机网络下不可用。
- **push 时弹出「需要授权」**：正常现象。认证私钥放在 `%USERPROFILE%\.ssh`，DSH 的受限沙箱读不到，需要允许一次「完全权限」。只影响 fetch/push，平时改文件、提交、看差异都不需要。
- **文件全部显示被修改**：换行符问题，仓库已用 `.gitattributes` 统一，`git add --renormalize .` 后提交一次即可。
- **换电脑**：重新生成密钥并把公钥加到 GitHub，再 `git clone git@github.com:Field-Civilization/Field-Civilization-Hub.git`。
