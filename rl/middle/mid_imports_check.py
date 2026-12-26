"""In the MILES container, with the job's PYTHONPATH: every module the connection layer's hooks import at call time
loads, and the plug-ins work on a fake call (autocompact reads Relay's own signal grammar). Prints MID IMPORTS OK.
    python3 mid_imports_check.py
"""
import sys
from types import SimpleNamespace as NS

import mid_core
import mid_plugins
import miles_hooks  # noqa: F401  (the generic reward post-process)
import miles_hooks_clm  # noqa: F401  (clm's efficiency channel, reward_func, filters)
import miles_hooks_fold  # noqa: F401  (folding: the outcome reward + FoldAgent's scope judge)

mid_core._default_postprocess()
assert mid_core.strict({"role": "user", "content": "a"}, {"role": "user", "content": "a"})
harness = NS(harness={"response_id": "h", "commands": ['echo "[compact]"']}, parent=None)
own = NS(harness=None, parent=harness)
assert mid_plugins.PLUGINS["autocompact"].train_own(own) is True
assert mid_plugins.PLUGINS["autocompact"].train_own(NS(harness=None, parent=NS(harness={"commands": ["ls"]}, parent=None))) is False
assert mid_plugins.PLUGINS["clm"].alone(NS(harness={"edit": True})) == "edit"
assert mid_plugins._fold_signal(['echo "[branch] 2 :: look up X"']) == "branch"   # folding reads Relay's grammar
assert miles_hooks_fold.verdict("<good> ok") == 1
print("MID IMPORTS OK", sys.version.split()[0])
