# Contributing to EdgeInstant

For a bug report, include the model edition, Python and PyTorch versions, device, a small reproducible input and the expected and observed behavior. Use recordings and images you have permission to share. Remove private data and credentials.

For a code change, keep the patch focused and include a test that demonstrates the behavior. Run the relevant tests from the repository root. For example, to check the local server and demo, run

```sh
pip install ".[server]"
python -m unittest tests.server.test_demo
```

If you change the WebSocket interface, update the [protocol](docs/release/duplex.md) and the [examples](examples/) together. In your pull request, list the checks you ran and any hardware needed to reproduce them.
