"""Load exact shared real membership and targets; no random split, no PyTorch."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def load_protocol(package, real_root):
    from datasets import load_from_disk
    package, real_root = Path(package), Path(real_root)
    expected = json.loads((package / "SHA256SUMS.json").read_text())
    for name in ["real_manifest.jsonl", "labels.json"]:
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"Changed protocol file: {name}")
    labels = json.loads((package / "labels.json").read_text())
    frame = pd.read_json(package / "real_manifest.jsonl", lines=True)
    assert len(frame) == 2603 and frame.image_id.is_unique
    assert frame.groupby("split").size().to_dict() == {"train":1708,"validation":395,"test":500}
    assert "real/validation/34" not in set(frame.image_id)
    assert frame.source.eq("real").all()
    ids = {f"real/{s}/{i}" for s,n in [("train",131),("validation",396),("test",2077)] for i in range(n)}
    assert set(frame.image_id) == ids - {"real/validation/34"}
    if (real_root / "dataset_dict.json").is_file():
        raw = load_from_disk(str(real_root))
    else:
        raw = {s: load_from_disk(str(real_root / s)) for s in ["train","validation","test"]}
    assert {s:len(raw[s]) for s in ["train","validation","test"]} == {"train":131,"validation":396,"test":2077}
    # Metadata-only reads: do not decode images, including the test partition.
    annotations = {s: raw[s].select_columns(["misleader"])["misleader"] for s in raw}
    for row in frame.itertuples():
        assert row.image_id == f"real/{row.original_split}/{row.original_index}"
        assert set(row.misleader) <= set(labels)
        assert set(annotations[row.original_split][int(row.original_index)]) == set(row.misleader), row.image_id
        assert int(row.is_misleading) == int(bool(row.misleader))
    frames = {s:frame.loc[frame.split.eq(s)].reset_index(drop=True) for s in ["train","validation","test"]}
    targets = {}
    for split, rows in frames.items():
        binary = rows.is_misleading.to_numpy(dtype=np.float32).reshape(-1,1)
        categories = np.array([[float(c in names) for c in labels] for names in rows.misleader], dtype=np.float32)
        targets[split] = {"binary":binary, "issues":categories}
    print("Exact real split verified: train 1708 | validation 395 | test 500")
    return {"frames":frames, "targets":targets, "labels":labels, "raw":raw}


def make_tf_dataset(protocol, split, preprocess, image_shape, batch_size=32, shuffle=False):
    """Return images and two targets; preserve membership and original row lookup.

    preprocess(PIL_RGB) must return the correct float32 HWC input for YOUR model.
    This loader does not implement training losses or conditional category loss.
    """
    import tensorflow as tf
    if split not in {"train","validation","test"}:
        raise ValueError(split)
    if shuffle and split != "train":
        raise ValueError("Keep validation/test order fixed for prediction alignment")
    rows = protocol["frames"][split]
    targets = protocol["targets"][split]
    def generator():
        for i,row in enumerate(rows.itertuples()):
            rgba = protocol["raw"][row.original_split][int(row.original_index)]["image"].convert("RGBA")
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"),rgba).convert("RGB")
            image = np.asarray(preprocess(rgb), dtype=np.float32)
            if image.shape != tuple(image_shape) or not np.isfinite(image).all():
                raise ValueError(f"Invalid preprocessed image: {row.image_id}")
            yield image, {"binary":targets["binary"][i], "issues":targets["issues"][i]}
    dataset = tf.data.Dataset.from_generator(generator, output_signature=(
        tf.TensorSpec(tuple(image_shape),tf.float32),
        {"binary":tf.TensorSpec((1,),tf.float32),"issues":tf.TensorSpec((12,),tf.float32)}))
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(rows)))
    if shuffle:
        dataset = dataset.shuffle(min(len(rows),256),seed=42,reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(1)
