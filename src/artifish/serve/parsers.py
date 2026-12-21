"""Parser names shipped with vLLM 0.35.

A misspelt parser stops the server only after the weights have been fetched, so
unknown names are flagged up front. Plugins can add others, which is why callers
warn instead of refusing.
"""

from __future__ import annotations

_TOOL = """
apertus beam cohere_command3 cohere_command4 deepseek_v3 deepseek_v31 deepseek_v32 deepseek_v4
deepseek_v41 dots ernie45 functiongemma gemma4 gigachat3 glm45 glm47 granite granite-20b-fc
granite4 granite_toolcall_parser hermes hf hunyuan_a13b hy_v3 hy_v4 inkling internlm k2_horizon
kimi_k2 kimi_k3 lfm2 ling3 llama3_json llama4_json llama4_pythonic longcat mimo minicpm5
minimax_m2 minimax_m3 mistral muse muse_glimmer musespark olmo3 openai phi4_mini_json plamo3
poolside_v1 pythonic qwen3_coder qwen3_json qwen3_xml ripple seed_oss step3 step3p5 step5 xlam
zaya zaya_xml
"""

_REASONING = """
beam cohere_command3 cohere_command4 deepseek_r1 deepseek_v3 deepseek_v4 deepseek_v41 ernie45
gemma4 glm45 glm47 granite granite_thinking_parser hf holo2 hunyuan_a13b hy_v3 hy_v4 inkling
k2_horizon kimi_k2 kimi_k3 ling3 mimo minicpmv minimax_m2 minimax_m2_append_think minimax_m3
mistral muse muse_glimmer musespark nemotron_v3 olmo3 openai_gptoss plamo3 poolside_v1 qwen3
ripple seed_oss step3 step3p5 step5 zaya
"""

TOOL_PARSERS = frozenset(_TOOL.split())
REASONING_PARSERS = frozenset(_REASONING.split())
