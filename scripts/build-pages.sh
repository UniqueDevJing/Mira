#!/usr/bin/env bash
# 组装 GitHub Pages 静态站点到 _site/（本地验证与 CI 共用同一口径）。
#
# 布局与后端部署保持一致：index.html 在站点根、资源在 web/ 子目录，
# 页面内全部使用相对路径（web/common.css 等），因此同一产物在
# https://uniquedevjing.github.io/Mira/（base=/Mira/）与根路径下都能打开，
# 无需构建期改写 base。
#
# admin.html 不发布：管理后台依赖后端 /health、/metrics，静态托管下无意义。
# 问答在 Pages 上由 web/demo.js 的预置知识库降级承担，界面明确标注演示。
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf _site
mkdir -p _site/web
cp web/index.html _site/index.html
cp web/common.css web/common.js web/icons.js web/markdown.js web/demo.js _site/web/
touch _site/.nojekyll

# 未知路径回演示首页（按首段路径推导项目 base，如 /Mira/，不写死仓库名）
cat > _site/404.html <<'HTML'
<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<title>Mira 演示</title>
<script>location.replace('/' + location.pathname.split('/')[1] + '/');</script>
</head><body>正在跳转到 Mira 演示首页…</body></html>
HTML

# ── 自检：相对路径 + 演示标注，任一不满足即失败（防发布出假装连后端的页面）
fail() { echo "FAIL: $1" >&2; exit 1; }
for f in index.html 404.html .nojekyll web/common.css web/common.js web/icons.js web/markdown.js web/demo.js; do
  [ -f "_site/$f" ] || fail "缺少 _site/$f"
done
if grep -Eq '(src|href)="/' _site/index.html; then
  fail "index.html 存在根绝对路径资源引用，/Mira/ 子路径下会 404"
fi
grep -q '演示模式' _site/index.html || fail "index.html 缺少演示模式标注"
grep -q '预置知识库' _site/web/demo.js || fail "demo.js 缺少预置知识库说明"
grep -q 'github\.io' _site/web/demo.js || fail "demo.js 缺少 github.io 演示启用条件"

echo "PASS: _site 组装完成"
find _site -type f | sort
