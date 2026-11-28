import sys
sys.path.insert(0, "/content/colab-agent")
# The kernel may have run an earlier deployment's agent (更换模型 launches again in the same kernel): drop
# its cached modules so this deployment's uploaded agent code is the one imported.
for _name in [n for n in sys.modules if n == "agent" or n.startswith("agent.")]:
    del sys.modules[_name]
from agent.main import main; main("/content/colab-agent/plan.json")
