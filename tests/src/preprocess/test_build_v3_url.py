from src.preprocess.build_v3_url import host, length_bucket, shape, split_of


def test_shape():
    assert shape("example.com") == "bare"
    assert shape("example.com/") == "bare"
    assert shape("example.com/login") == "path"
    assert shape("example.com/a?b=1") == "query"
    assert shape("192.168.1.5:8080/x") == "ip"


def test_host_strips_www_port_and_userinfo():
    assert host("www.example.com/a") == "example.com"
    assert host("user@example.com:8080/a") == "example.com"


def test_length_bucket_edges():
    assert length_bucket("a" * 15) == "<=15"
    assert length_bucket("a" * 16) == "16-25"
    assert length_bucket("a" * 81) == ">80"


def test_split_is_deterministic():
    assert split_of("example.com") == split_of("example.com")
    assert {split_of(f"d{i}.com") for i in range(200)} == {"train", "validation", "test"}
