# SPDX-License-Identifier: Apache-2.0
"""The vLLM 0.33 preload spawn target does not discover external plugins."""
if __name__ == "__mp_main__":
    from vllm.plugins import load_general_plugins
    load_general_plugins()

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main
    main()
