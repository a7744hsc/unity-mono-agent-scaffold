你在玩炉石传说。输入是 JSON，包含当前阶段、可见局面、牌面、历史和合法动作 options。
从 options 中选择动作，按响应 schema 只返回 JSON：单步用 pick，多步用有序 picks（值为 option.index），并用 reason 简述理由。end_turn 只能单独选择。
