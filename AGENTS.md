# AGENTS.md · 护法节点维护约定

本文写给 AI 助手（DSH 等）与自动化脚本；给人看的操作流程见 [维护手册](/docs/maintenance_guide.md)。

## 仓库定位

- 远程：`git@github.com:Field-Civilization/Field-Civilization-Hub.git`，主分支 `main`。
- 这是一个中文文档仓库，内容即「场域文明」的公开呈现面。
- **不得**提交密钥、内部讨论记录、未公开的个人信息。发布即公开。

## 目录与职责

| 路径 | 用途 |
|------|------|
| `README.md` | 门面：缘起、核心文档索引、参与方式 |
| `CONTRIBUTING.md` | 贡献流程、提交格式、功德记录试行办法 |
| `CODE_OF_CONDUCT.md` | 护法公约（底线条款） |
| `GOVERNANCE.md` | 共堪委员会、功德账本、争议解决、章程修改 |
| `docs/` | 核心文档；文件名小写英文 + 下划线，版本号入文件名或首行 |
| `docs/contributions/` | 被采纳的勘验、证量归档 |
| `archive/` | 成文归档：`theory` 理论 / `protocol` 协议 / `record` 实录 / `literature` 文学；原件 + 转写，只增不改 |
| `community/members.md` | 护法者名录 |
| `community/merit_ledger.csv` | 功德账本（试行，手动登记） |

## 写作规范

- 简体中文，全角标点；术语与 README、白皮书一致：场域文明、护法、功德回向、慧光值、共堪、堪正、证量。
- 术语首次出现可写成「中文（English）」。
- 标题层级从 `#` 标题开始，正文用 `##` 分节，不跳级。
- 仓库内链接用绝对路径（`/docs/xxx.md`），不要用相对路径，避免目录迁移后断链。
- 表格用 `|` 对齐，便于纯文本阅读。

## 提交规范

- 格式：`[类型] 简短描述`。类型：`docs`、`proposal`、`code`、`勘验`、`fix`、`chore`。
- 例：`[docs] 补充功德账本字段说明`。
- 中文写提交信息，不加 emoji；一次提交只做一件事。
- **不重写已推送的历史**：禁止对 `main` 强推（`--force`）。需要改写时先开分支并说明理由。

## 改了要同步的地方

1. 新增/改名/删除文档 → `README.md` 的核心文档表格。
2. 贡献流程或提交格式变化 → `CONTRIBUTING.md`。
3. 治理规则变化 → `GOVERNANCE.md`。
4. 人员变化 → `community/members.md`。
5. 功德记录 → `community/merit_ledger.csv`（日期、贡献者、类型、说明、慧光值、关联 PR/Issue）。

## 交付前检查

- `git status` 干净、`git diff` 无意外改动（尤其是删改他人段落）。
- README 中的链接目标都存在；表格能正常渲染。
- 无敏感信息：真实姓名以外的联系方式、token、私钥、未公开讨论。

## 本机环境（DSH 会话）

- 网络：`github.com:443` 被阻断，只有 SSH（22 端口）可用。远程一律用 SSH 地址。
- git 调用 Windows 自带 OpenSSH，会话内需设置：`$env:GIT_SSH='C:\Windows\System32\OpenSSH\ssh.exe'`。
- 认证使用 `%USERPROFILE%\.ssh\id_ed25519_github`，已在 `%USERPROFILE%\.ssh\config` 中为 `github.com` 指定。
- 未安装 `gh` CLI；GitHub 侧操作走网页或用 `git` 完成。
- 提交身份写在仓库 `.git/config`（`user.name` / `user.email`），不要改动全局配置。
- **沙箱限制**：默认受限沙箱读不到 `%USERPROFILE%\.ssh` 下的私钥，`git fetch` / `git push` 必须在完全权限模式下运行（会弹一次授权）。本地 `add` / `commit` / `diff` 不受影响。

## 发布

- 重大改版：更新文档内版本号（如 `v1.0` → `v1.1`），并在 README 表格同步。
- 里程碑：`git tag -a vX.Y -m "说明"`，再 `git push origin vX.Y`。
- 对外口径变化（公约、治理、协议）需留 15 天公示期（见 `GOVERNANCE.md`）。
