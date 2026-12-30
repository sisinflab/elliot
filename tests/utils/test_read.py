import pytest
import numpy as np

from elliot.utils.folder import file_full_name, path_joiner
from elliot.utils.read import Reader

from tests.utils import reader_folder, reader_path


reader = Reader()

read_tabular = reader.read_tabular
read_sequence_tabular = reader.read_sequence_tabular
read_folder = reader.read_folder
read_model = reader.read_model
read_json = reader.read_json
read_npy = reader.read_npy
read_triples_as_tuples = reader.read_triples_as_tuples


class TestReadTabular:

    def test_no_header(self):
        path = reader_path("data_no_header")

        df = read_tabular(path, header=False)

        assert list(df.columns) == [0, 1, 2]
        assert df.shape == (2, 3)

    def test_with_header(self):
        path = reader_path("data")

        df = read_tabular(path, header=True)

        assert list(df.columns) == ["userId", "itemId", "rating"]
        assert df.shape[0] == 1

    def test_columns_positional_selection_and_reorder(self):
        path = reader_path("data")

        df = read_tabular(path, header=True, columns=[2, 0])

        assert list(df.columns) == ["rating", "userId"]
        assert df.iloc[0].tolist() == [5, 1]

    def test_columns_semantic_selection(self):
        path = reader_path("data")

        df = read_tabular(path, header=True, columns=["itemId", "rating"])

        assert list(df.columns) == ["itemId", "rating"]

    def test_no_columns_matched_returns_empty(self):
        path = reader_path("data")

        df = read_tabular(path, header=True, columns=["nonexistent"])

        assert df.empty

    def test_datatypes_applied(self):
        path = reader_path("data")

        df = read_tabular(
            path, header=True, columns=["userId", "rating"], datatypes={"rating": "float"}
        )

        assert df["rating"].dtype == float

    def test_empty_file_returns_empty_dataframe(self):
        path = reader_path("empty")

        df = read_tabular(path, header=False, columns=["userId", "itemId"])

        assert df.empty
        assert list(df.columns) == ["userId", "itemId"]

    def test_callback_fn_applied(self):
        path = reader_path("data")

        df = read_tabular(
            path, header=True,
            callback_fn=lambda d, add: d.assign(rating=d["userId"] + add), add=10
        )

        assert list(df["rating"]) == [11]


class TestReadSequenceTabular:

    def test_wide_no_header(self):
        path = reader_path("wide_no_header")

        df = read_sequence_tabular(path, format="wide", header=False, columns=["userId"])

        assert list(df.columns) == ["userId", "itemId", "_sourceRow"]
        assert df.shape[0] == 5
        assert list(df[df["userId"] == "1"]["itemId"]) == ["1", "2", "3"]
        assert list(df[df["userId"] == "2"]["itemId"]) == ["4", "5"]
        assert list(df["_sourceRow"]) == [0, 0, 0, 1, 1]

    def test_wide_with_header(self):
        path = reader_path("wide")

        df = read_sequence_tabular(path, format="wide", header=True, columns=["userId"])

        assert df.shape[0] == 5
        assert list(df[df["userId"] == "1"]["itemId"]) == ["1", "2", "3"]

    def test_wide_track_source_rows_disabled(self):
        path = reader_path("wide")

        df = read_sequence_tabular(path, format="wide", header=True, columns=["userId"], track_source_rows=False)

        assert df.shape[0] == 5
        assert "_sourceRow" not in df.columns

    def test_inline_with_timestamp(self):
        path = reader_path("inline")

        df = read_sequence_tabular(
            path, format="inline", header=True, columns=["userId", "sequence", "timestamp"]
        )

        assert list(df.columns) == ["userId", "timestamp", "_sourceRow", "itemId"]
        assert df.shape[0] == 5
        u1 = df[df["userId"] == 1]
        assert list(u1["itemId"]) == ["1", "2", "3"]
        assert (u1["timestamp"] == 10).all()
        assert list(df["_sourceRow"]) == [0, 0, 0, 1, 1]

    def test_inline_without_timestamp(self):
        path = reader_path("inline")

        df = read_sequence_tabular(path, format="inline", header=True, columns=["userId", "sequence"])

        assert list(df.columns) == ["userId", "_sourceRow", "itemId"]
        assert df.shape[0] == 5

    def test_inline_custom_sequence_sep(self):
        path = reader_path("inline_custom_seq_sep")

        df = read_sequence_tabular(
            path, format="inline", header=True, columns=["userId", "sequence"], sequence_sep=","
        )

        assert list(df["itemId"]) == ["1", "2", "3"]

    def test_inline_missing_required_column(self):
        path = reader_path("inline_missing_required_column")

        df = read_sequence_tabular(path, format="inline", header=True, columns=["userId", "sequence"])

        assert df.empty

    @pytest.mark.parametrize("format", ["wide", "inline"])
    def test_empty_file(self, format):
        path = reader_path("empty")

        df = read_sequence_tabular(path, format=format, header=False, columns=["userId"])

        assert df.empty
        assert list(df.columns) == ["userId", "itemId"]


class TestReadSequenceTabularFailures:

    def test_invalid_format(self):
        path = reader_path("wide_no_header")

        with pytest.raises(ValueError):
            read_sequence_tabular(path, format="invalid_format")


class TestReadFolder:

    def test_lists_only_files(self):
        path = reader_path(folder="folder")

        files = read_folder(path)

        assert {file_full_name(f) for f in files} == {"a.tsv", "b.csv"}

    def test_filter_by_pattern(self):
        path = reader_path(folder="folder")

        files = read_folder(path, patterns="*a.tsv")

        assert [file_full_name(f) for f in files] == ["a.tsv"]

    def test_filter_by_extension(self):
        path = reader_path(folder="folder")

        files = read_folder(path, ext=[".tsv"])

        assert [file_full_name(f) for f in files] == ["a.tsv"]


class TestReadModel:
    path = path_joiner(reader_folder, "best-weights-mymodel.pth")

    def test_reads_model_by_path(self):
        assert read_model(self.path) == {"weights": [1, 2, 3]}

    def test_accepted_extension(self):
        assert read_model(self.path, ext=[".pt", ".pth"]) == {"weights": [1, 2, 3]}


class TestReadModelFailures:

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            read_model(path_joiner(reader_folder, "missing.pth"))

    def test_extension_not_accepted(self):
        with pytest.raises(ValueError):
            read_model(path_joiner(reader_folder, "best-weights-mymodel.pth"), ext=[".pt"])


class TestReadJson:

    def test_reads_json(self):
        path = reader_path("data", ext="json")

        data = read_json(path)

        assert data == {"a": 1, "b": [1, 2, 3]}


class TestReadNpy:
    path = reader_path("features", ext="npy")

    def test_loads_full_array(self):
        loaded = read_npy(self.path)

        assert loaded.tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert not isinstance(loaded, np.memmap)

    def test_mmap_mode_returns_memmap_without_full_copy(self):
        loaded = read_npy(self.path, mmap_mode="r")

        assert isinstance(loaded, np.memmap)
        assert loaded.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    def test_ids_map_every_id_to_its_row(self):
        matrix, rows = read_npy(self.path, mmap_mode="r", ids=True)

        assert isinstance(matrix, np.memmap)
        assert matrix.tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert rows == {"1": 0, "2": 1}


class TestReadNpyFailures:

    @pytest.mark.parametrize("ids, match", [
        ("1\n", "names 1 rows"),
        ("1\n2\n3\n", "names 3 rows"),
        ("1\n1\n", "more than once"),
        ("1\n\n", "empty id"),
    ])
    def test_ids_not_naming_every_row_once(self, tmp_path, ids, match):
        path = str(tmp_path / "features.npy")
        np.save(path, np.zeros((2, 3)))
        (tmp_path / "features_ids.tsv").write_text(ids)

        with pytest.raises(ValueError, match=match):
            read_npy(path, ids=True)


class TestReadTriplesAsTuples:

    def test_tsv_splits_on_tab(self):
        path = reader_path("triples")

        triples = read_triples_as_tuples(path)

        assert triples == [("e1", "rel1", "e2"), ("e2", "rel2", "e3")]

    def test_non_tsv_splits_on_whitespace(self):
        path = reader_path("triples", ext="txt")

        triples = read_triples_as_tuples(path)

        assert triples == [("e1", "rel1", "e2"), ("e2", "rel2", "e3")]

    def test_reads_utf8_regardless_of_platform_default(self):
        path = reader_path("triples_utf8")

        triples = read_triples_as_tuples(path)

        assert triples == [("café", "relà", "naïve")]


if __name__ == '__main__':
    pytest.main()
