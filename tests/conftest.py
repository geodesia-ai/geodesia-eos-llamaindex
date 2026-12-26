import pytest
from fake_eos import KEY, FakeEos

from llama_index.postprocessor.geodesia_eos import GeodesiaEOS


@pytest.fixture
def fake():
    s = FakeEos(); yield s; s.shutdown(); s.server_close()


@pytest.fixture
def eos(fake): return GeodesiaEOS(fake.url, KEY)
