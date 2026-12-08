"""Extract only required Task 3 data from the supplied course archive."""

import argparse
import io
import zipfile
from pathlib import Path


def extract(archive, destination):
    destination = Path(destination).resolve()
    required = {
        "course_pack/cards_practice.csv",
        "course_pack/shap_cards.csv",
        "course_pack/cards_raw.parquet",
        "models/lgbm_gate1__v001/run.json",
        "models/lgbm_gate1__v001/freq_maps.json",
    }
    with zipfile.ZipFile(archive) as outer:
        matches = [n for n in outer.namelist() if n.endswith("IAVD_3.7_ML_team.zip")]
        if len(matches) != 1:
            raise ValueError("Ожидался один IAVD_3.7_ML_team.zip в архиве")
        with zipfile.ZipFile(io.BytesIO(outer.read(matches[0]))) as inner:
            for name in inner.namelist():
                relative = "/".join(Path(name).parts[1:])
                if relative not in required:
                    continue
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError("Путь выходит за папку данных")
                payload = inner.read(name)
                if target.exists() and target.read_bytes() != payload:
                    raise FileExistsError(f"Существующий файл отличается: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                required.remove(relative)
    if required:
        raise FileNotFoundError(f"Нет файлов в архиве: {sorted(required)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "materials/task3/ml",
    )
    args = parser.parse_args()
    extract(args.archive, args.output)
    print(args.output.resolve())
