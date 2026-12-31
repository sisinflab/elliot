import os
import pytest
import torch

from elliot.utils import device as device_module
from elliot.utils.device import configure_device


@pytest.fixture(autouse=True)
def keep_devices(monkeypatch):
    # The selected device and the GPUs visible to CUDA are global: restored after every test
    monkeypatch.setattr(device_module, "_DEVICE", device_module._DEVICE)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ELLIOT_DEVICE", raising=False)


class TestConfigureDevice:

    def test_gpu(self):
        device = configure_device("cuda:3")

        # The only GPU visible to CUDA, used as `cuda` (the CPU without CUDA)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
        assert device.type == ("cuda" if torch.cuda.is_available() else "cpu")

    def test_cpu(self):
        device = configure_device("cpu")

        assert device == torch.device("cpu")
        assert "CUDA_VISIBLE_DEVICES" not in os.environ

    def test_environment_variable(self, monkeypatch):
        monkeypatch.setenv("ELLIOT_DEVICE", "cpu")

        assert configure_device() == torch.device("cpu")

    def test_auto(self):
        # The first available among CUDA, MPS and CPU
        assert configure_device("auto") == device_module._auto_device()


if __name__ == "__main__":
    pytest.main()
