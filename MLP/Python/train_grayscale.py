import csv
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent / "data"

RAW_DIR = BASE_DIR / "mnist_raw"
SAVE_DIR = BASE_DIR / "mnist_per_image"

SEED = 42

TRAIN_SIZE = 55000
VAL_SIZE = 5000
TEST_SIZE = 10000

COUNTS = {
    "train": TRAIN_SIZE,
    "validation": VAL_SIZE,
    "test": TEST_SIZE
}


# ==================================================
# 2. DEC / HEX Lookup Table
# ==================================================

DEC = tuple(f"{n}\n" for n in range(256))
HEX = tuple(f"{n:02X}\n" for n in range(256))


# ==================================================
# 3. Dataset Index Validation
# ==================================================

def validate_indices(splits):

    for name, count in COUNTS.items():

        if splits[name].shape != (count,):

            raise ValueError(
                f"Invalid indices: {name}"
            )

    # Training / Validation 중복 검사
    train_val = np.concatenate(
        (splits["train"], splits["validation"])
    )

    if not np.array_equal(
        np.sort(train_val),
        np.arange(TRAIN_SIZE + VAL_SIZE)
    ):
        raise ValueError(
            "Training / Validation indices overlap "
            "or omit samples."
        )

    # Original Test Set 유지 확인
    if not np.array_equal(
        splits["test"],
        np.arange(TEST_SIZE)
    ):
        raise ValueError("Invalid Test Set indices")


# ==================================================
# 4. Dataset Split
# ==================================================

def get_indices():

    old_txt = BASE_DIR / "mnist_fixed_txt"
    old_bin = BASE_DIR / "mnist_fixed"

    # 기존 TXT Dataset이 존재할 경우
    if old_txt.exists():

        splits = {
            name: np.loadtxt(
                old_txt / name / "indices.txt",
                dtype=np.int64
            )
            for name in COUNTS
        }

        print("Reusing previous TXT split indices.")

    # 기존 Binary Dataset이 존재할 경우
    elif old_bin.exists():

        splits = {
            name: np.load(
                old_bin / name / "indices.npy",
                allow_pickle=False
            )
            for name in COUNTS
        }

        print("Reusing previous binary split indices.")

    # Dataset 최초 생성
    else:

        generator = torch.Generator().manual_seed(SEED)

        indices = torch.randperm(
            TRAIN_SIZE + VAL_SIZE,
            generator=generator
        ).numpy()

        splits = {
            "train": indices[:TRAIN_SIZE],
            "validation": indices[TRAIN_SIZE:],
            "test": np.arange(TEST_SIZE)
        }

    validate_indices(splits)

    return splits


# ==================================================
# 5. Save Dataset
# ==================================================

def save_split(name, dataset, indices):

    # Directory 생성
    folder = SAVE_DIR / name

    dec_dir = folder / "dec"
    hex_dir = folder / "hex"

    dec_dir.mkdir(parents=True)
    hex_dir.mkdir()

    # Label별 Counter
    label_count = [0] * 10

    # Manifest 파일 생성
    with (folder / "manifest.csv").open(
        "x",
        encoding="ascii",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "filename",
            "label",
            "label_index",
            "source_index"
        ])

        # 이미지별 TXT 파일 생성
        for i, source_index in enumerate(indices, start=1):

            source_index = int(source_index)

            # Image / Label 추출
            image = dataset.data[source_index].numpy()
            label = int(dataset.targets[source_index])

            # 28 x 28 → 784
            image = image.reshape(-1)

            # Data Validation
            if (
                image.size != 784
                or image.dtype != np.uint8
                or not 0 <= label <= 9
            ):
                raise ValueError(
                    f"Invalid MNIST sample: {source_index}"
                )

            # Label별 Counter 증가
            label_count[label] += 1

            number = label_count[label]

            # 파일명 생성
            filename = f"label{label}_{number}.txt"

            # --------------------------------------
            # Decimal TXT 저장
            # --------------------------------------

            with (dec_dir / filename).open(
                "x",
                encoding="ascii",
                newline="\n"
            ) as dec_file:

                dec_file.write(
                    "".join(DEC[pixel] for pixel in image)
                )

            # --------------------------------------
            # Hexadecimal TXT 저장
            # --------------------------------------

            with (hex_dir / filename).open(
                "x",
                encoding="ascii",
                newline="\n"
            ) as hex_file:

                hex_file.write(
                    "".join(HEX[pixel] for pixel in image)
                )

            # --------------------------------------
            # Manifest 저장
            # --------------------------------------

            writer.writerow([
                filename,
                label,
                number,
                source_index
            ])

            # 진행 상황 출력
            if i % 5000 == 0 or i == len(indices):

                print(
                    f"{name}: "
                    f"{i}/{len(indices)} images saved",
                    flush=True
                )

    # Label별 이미지 개수 출력
    print(f"\n{name} Label Counts")

    for label in range(10):

        print(
            f"Label {label}: "
            f"{label_count[label]}"
        )


# ==================================================
# 6. Check Existing Dataset
# ==================================================

def verify_existing():

    # Dataset 생성 완료 여부 확인
    if not (SAVE_DIR / "complete.txt").is_file():

        raise RuntimeError(
            "Incomplete Dataset exists. "
            "Rename the existing directory "
            "before generating a new Dataset."
        )

    for name, count in COUNTS.items():

        folder = SAVE_DIR / name

        # Manifest 읽기
        with (folder / "manifest.csv").open(
            encoding="ascii",
            newline=""
        ) as f:

            names = [
                row["filename"]
                for row in csv.DictReader(f)
            ]

        expected = set(names)

        # 이미지 개수 및 파일명 중복 확인
        if len(names) != count or len(expected) != count:

            raise RuntimeError(
                f"Invalid manifest: {name}"
            )

        # DEC / HEX 파일 존재 여부 검사
        for fmt in ("dec", "hex"):

            actual = {
                path.name
                for path in (folder / fmt).glob("*.txt")
                if path.is_file()
            }

            if actual != expected:

                raise RuntimeError(
                    f"Missing or unexpected files: {name}/{fmt}"
                )


# ==================================================
# 7. Prepare MNIST Dataset
# ==================================================

def prepare_mnist():

    # 기존 Dataset 확인
    if SAVE_DIR.exists():

        verify_existing()

        print("Dataset already exists.")
        print("Using existing Dataset.")
        print("Dataset was not overwritten.")

        return

    # Dataset Index 생성
    indices = get_indices()

    # MNIST Download
    original_train = MNIST(
        root=RAW_DIR,
        train=True,
        download=True
    )

    original_test = MNIST(
        root=RAW_DIR,
        train=False,
        download=True
    )

    # Dataset 저장 Directory 생성
    SAVE_DIR.mkdir()

    # Training Set 저장
    save_split(
        "train",
        original_train,
        indices["train"]
    )

    # Validation Set 저장
    save_split(
        "validation",
        original_train,
        indices["validation"]
    )

    # Test Set 저장
    save_split(
        "test",
        original_test,
        indices["test"]
    )

    # Dataset 생성 완료 기록
    (SAVE_DIR / "complete.txt").write_text(
        "Export complete.\n",
        encoding="ascii"
    )

    print("\nMNIST Dataset Generation Complete.")
    print(f"Save Directory: {SAVE_DIR}")


# ==================================================
# 8. Main
# ==================================================

if __name__ == "__main__":

    prepare_mnist()