# SPDX-License-Identifier: Apache-2.0
"""The vLLM 0.33 preload spawn target does not discover external plugins."""
# Spawned preload workers resolve placement independently of the parent.
if __name__ in ("__main__", "__mp_main__"):
    from hcu_adapter.features.glm54.preload import use_default_08
    use_default_08()

if __name__ == "__mp_main__":
    from vllm.plugins import load_general_plugins
    load_general_plugins()

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main
    main()
