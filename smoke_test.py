import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


def main():
    repo = Path(__file__).resolve().parent
    env = {**os.environ, "OMP_NUM_THREADS": "2"}

    def run(script, *args):
        return subprocess.run([sys.executable, str(repo / script), *map(str, args)],
                              cwd=repo, env=env, check=True)

    with TemporaryDirectory(prefix="rosetta-smoke-") as directory:
        root = Path(directory)
        for split in ("train", "valid"):
            writer = root / "data" / split / f"{split}_writer"
            writer.mkdir(parents=True)
            for index, text in enumerate(("red fox", "fox runs"), 1):
                image = Image.new("RGB", (180, 48), "white")
                ImageDraw.Draw(image).text((10, 8), text, fill="black",
                                           font=ImageFont.load_default(size=24))
                image.save(writer / f"line_{index}.png")
                (writer / f"line_{index}.txt").write_text(text, encoding="utf-8")

        common = ("--device", "cpu", "--dataset-root", root / "data",
                  "--max-batches", 1, "--max-length", 8)
        checkpoints = root / "checkpoints"
        run("generic_trainer.py", "--mode", "train", "--data-mode", "real",
            "--no-augmentation", "--epochs", 1, "--output-dir", checkpoints, *common)
        checkpoint, = checkpoints.glob("*.pt")
        run("generic_trainer.py", "--mode", "evaluate", "--checkpoint", checkpoint, *common)

        writer = root / "data" / "valid" / "valid_writer"
        run("predict.py", "--checkpoint", checkpoint, "--device", "cpu",
            "--query", writer / "line_2.png", "--context", writer / "line_1.png", "red fox",
            "--max-length", 8)
    print("Smoke test passed. The temporary checkpoint came from one training batch.")


if __name__ == "__main__":
    main()
