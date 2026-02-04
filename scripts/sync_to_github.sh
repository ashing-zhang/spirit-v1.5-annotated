#!/bin/bash

# ==============================================================================
# Script: sync_to_github.sh
# Description: Automate git add, commit, and push operations.
# Usage: ./scripts/sync_to_github.sh [commit_message]
# ==============================================================================

# 设置错误时退出
set -e

# 获取当前脚本所在目录的上一级目录（项目根目录）
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 进入项目根目录
cd "$PROJECT_ROOT" || { echo "Error: Cannot change directory to project root: $PROJECT_ROOT"; exit 1; }

# 获取 Commit Message，如果未提供则使用默认值（包含时间戳）
COMMIT_MSG="${1:-Auto sync: $(date '+%Y-%m-%d %H:%M:%S')}"

echo "========================================"
echo "🚀 Starting Git Sync..."
echo "📂 Project Root: $PROJECT_ROOT"
echo "📝 Commit Message: $COMMIT_MSG"
echo "========================================"

# 1. 添加所有修改
echo "➕ Adding changes..."
git add .

# 2. 检查是否有变更需要提交
if git diff-index --quiet HEAD --; then
    echo "ℹ️  No changes to commit."
else
    # 提交修改
    echo "💾 Committing changes..."
    git commit -m "$COMMIT_MSG"
fi

# 3. 获取当前分支名称
CURRENT_BRANCH=$(git symbolic-ref --short HEAD)
echo "🌿 Current Branch: $CURRENT_BRANCH"

# 4. 拉取远程更新（以防冲突）
echo "⬇️  Pulling updates from remote (rebase)..."
if git pull --rebase origin "$CURRENT_BRANCH"; then
    echo "   Already up to date or rebased successfully."
else
    echo "❌ Pull failed. Please resolve conflicts manually."
    exit 1
fi

# 5. 推送到远程仓库
echo "⬆️  Pushing to remote origin/$CURRENT_BRANCH..."
if git push origin "$CURRENT_BRANCH"; then
    echo "========================================"
    echo "✅ Sync completed successfully!"
    echo "========================================"
else
    echo "========================================"
    echo "❌ Push failed. Please check your network or permissions."
    echo "========================================"
    exit 1
fi
