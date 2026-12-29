# Contributing to AI Asset Studio

A useful first change can be a small reproducible fix, a test for a real edge case, or a correction to setup steps you tried on a clean machine.

## Start without Blender or a GPU

Fork the project, clone your fork, then open a terminal in the folder containing this file. With Python 3.10 or later, run:

```sh
python -m unittest -v test_studio
```

The tests use only the standard library. They create temporary queues and never launch generation. The fixture files are placeholders, not 3D assets. See `ai_asset_studio/core.py` for queue persistence and `ai_asset_studio/layout.py` for spacing in metres. The coordinates describe the bottom centre of each object.

## Report a problem

Search the [issues](https://github.com/LordLoneWolf/ai-asset-studio/issues) first. Include the smallest reproduction you can share, what you expected and what happened. For Blender issues include OS, Blender version, preset and whether TRELLIS only was enabled. Include GPU and backend revision for inference failures. Remove usernames, private paths, tokens and client data from logs.

## Test a Blender change

Run `python package_addon.py` in the repository root. Install the generated ZIP from disk in a clean Blender session. Choose a new writable test workspace. Never use a production queue or a workspace from an untrusted source. A local TRELLIS Studio installation is needed for generation. See the [setup guide](README.md#first-run).

For a queue UI change, add two images, add one again, and reopen the queue. Check order, duplicate handling and the state of Start Batch. For a layout change, use objects of different depths and check row clearance. Record which steps you actually ran and any untested paths.

## Open a pull request

Create a branch on your fork. Keep a single fix and its tests together. Link the relevant issue and describe the user-visible change, the reproduction and your test results. UI screenshots are helpful when they show no sensitive data. Clearly state if you could not test with a GPU.

Submit only work you have permission to distribute under GPL-3.0-or-later. Leave model weights, generated assets, third-party source trees, local settings, logs and build archives out of the pull request.
