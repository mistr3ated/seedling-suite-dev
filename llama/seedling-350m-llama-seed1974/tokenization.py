# Seedling — data and tokenization
# Released under the MIT License (see LICENSE).
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Downloads OpenWebText, trains a byte-level BPE tokenizer on it, and writes every document as one
# long stream of token ids (train.bin, val.bin). Run once before training:
#     python tokenization.py              # 10 GB, for the full run
#     python tokenization.py --gb 0.05    # 50 MB, for a quick test
#
# Or a half-and-half mix of FineWeb and FineWeb-Edu, tokenized with the existing tokenizer:
#     python tokenization.py --source fineweb-mix --tokens 40e9
#     python tokenization.py --source fineweb-mix --tokens 2e6 --data-dir data_test   # quick test

import argparse
import hashlib
import json
import os
import time

import numpy as np
from tokenizers import ByteLevelBPETokenizer
from tqdm import tqdm

from config import DataConfig

EOT = "<|endoftext|>"   # appended to every document so the model learns where one ends
PARQUET = "datasets/Skylion007/openwebtext@refs%2Fconvert%2Fparquet/plain_text/train/{:04d}.parquet"
N_SHARDS = 80


def download(cfg):
    """Read OpenWebText from Hugging Face's Parquet copy until target_gb of text is saved.
    Documents are separated by a NUL character so their own line breaks are kept."""
    path = os.path.join(cfg.data_dir, "openwebtext.txt")
    if os.path.exists(path):
        print(f"{path} exists, skipping download")
        return path
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    os.makedirs(cfg.data_dir, exist_ok=True)
    fs = HfFileSystem()
    target = int(cfg.target_gb * 1024**3)
    size = 0
    with open(path + ".part", "w", encoding="utf-8") as out, \
         tqdm(total=target, unit="B", unit_scale=True, desc="download") as bar:
        for shard in range(N_SHARDS):
            pf = pq.ParquetFile(fs.open(PARQUET.format(shard), block_size=16 << 20))
            for g in range(pf.num_row_groups):
                for text in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                    text = text.strip().replace("\0", "")
                    if not text:
                        continue
                    out.write(text + "\0")
                    n = len(text.encode("utf-8"))
                    size += n
                    bar.update(n)
                if size >= target:
                    break
            if size >= target:
                break
    os.rename(path + ".part", path)
    return path


def read_docs(path):
    """Yield documents one at a time without loading the whole file into memory."""
    rest = ""
    with open(path, "r", encoding="utf-8") as f:
        while chunk := f.read(1 << 22):
            *docs, rest = (rest + chunk).split("\0")
            yield from docs
    if rest:
        yield rest


def first_gb(docs, gb):
    limit, size = gb * 1024**3, 0
    for doc in docs:
        yield doc
        size += len(doc.encode("utf-8"))
        if size >= limit:
            return


def train_tokenizer(cfg, text_path):
    """Byte-level BPE, the GPT-2 tokenizer type (see the Tokenization chapter)."""
    tok_dir = os.path.join(cfg.data_dir, "tokenizer")
    if not os.path.exists(os.path.join(tok_dir, "vocab.json")):
        os.makedirs(tok_dir, exist_ok=True)
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(first_gb(read_docs(text_path), cfg.tokenizer_gb), vocab_size=cfg.tokenizer_vocab,
                                min_frequency=2, special_tokens=[EOT])
        tok.save_model(tok_dir)
    else:
        print("tokenizer exists, skipping training")
    return load_tokenizer(cfg.data_dir)


def load_tokenizer(data_dir="data"):
    tok_dir = os.path.join(data_dir, "tokenizer")
    tok = ByteLevelBPETokenizer(os.path.join(tok_dir, "vocab.json"), os.path.join(tok_dir, "merges.txt"))
    tok.add_special_tokens([EOT])
    return tok


def write_token_files(cfg, text_path, tok):
    """Concatenate all documents, each followed by <|endoftext|>, into one stream of token ids.
    Whole documents go to train or to val, so no article is split between the two."""
    paths = {s: os.path.join(cfg.data_dir, f"{s}.bin") for s in ("train", "val")}
    if all(os.path.exists(p) for p in paths.values()):
        print("train.bin and val.bin exist, skipping tokenization")
        return
    eot = tok.token_to_id(EOT)
    assert tok.get_vocab_size() < 2**16, "token ids are stored as uint16"
    counts = {"train": 0, "val": 0}
    files = {s: open(p, "wb") for s, p in paths.items()}
    doc_no = 0
    docs = []

    def flush():
        nonlocal doc_no
        for enc in tok.encode_batch(docs):
            split = "val" if doc_no % cfg.val_every_n_docs == 0 else "train"
            ids = np.array(enc.ids + [eot], dtype=np.uint16)
            files[split].write(ids.tobytes())
            counts[split] += len(ids)
            doc_no += 1
        docs.clear()

    for doc in tqdm(read_docs(text_path), desc="tokenize", unit=" docs"):
        docs.append(doc)
        if len(docs) == 2000:
            flush()
    flush()
    for f in files.values():
        f.close()
    print(f"{doc_no:,} documents   train tokens {counts['train']:,}   val tokens {counts['val']:,}")


# FineWeb + FineWeb-Edu, half each (Penedo et al., 2024). Both are read from their 100B-token samples at a
# fixed version, so the same token stream can be rebuilt later from data/manifest.json. FineWeb-Edu is a
# filtered part of FineWeb, so a document found in both is used only once (matched on its id).
MIX = {  # name: (Hugging Face dataset, version)
    "fineweb": ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc"),
    "edu": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"),
}


def mix_files(name):
    from huggingface_hub import HfApi
    repo, rev = MIX[name]
    tree = HfApi().list_repo_tree(repo, path_in_repo="sample/100BT", repo_type="dataset", revision=rev)
    return sorted(f.path for f in tree if f.path.endswith(".parquet"))


def read_source(name, q, stop):
    """Background reader: puts (file, ids, texts, token_counts) for each row group of one source on a queue, in file order."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    repo, rev = MIX[name]
    fs = HfFileSystem()
    for path in mix_files(name):
        g, n_groups, tries = 0, None, 0
        while n_groups is None or g < n_groups:
            if stop.is_set():
                return
            try:                                         # reopen and carry on at the same row group after a network error
                if tries or n_groups is None:
                    pf = pq.ParquetFile(fs.open(f"datasets/{repo}@{rev}/{path}", block_size=64 << 20))
                    n_groups = pf.num_row_groups
                t = pf.read_row_group(g, columns=["id", "text", "token_count"])
            except Exception as e:
                tries += 1
                if tries > 20:
                    raise
                print(f"{name} {path} row group {g}: {e!r}; retrying in {30 * tries} s", flush=True)
                time.sleep(30 * tries)
                continue
            tries = 0
            q.put((path, t.column("id").to_pylist(), t.column("text").to_pylist(), t.column("token_count").to_pylist()))
            g += 1
    q.put(None)


def write_mix_token_files(cfg, tok, target_tokens):
    """One stream of token ids from both sources: the next document always comes from the source with
    fewer tokens so far (by the datasets' own token counts), so the two stay half and half throughout.
    Every 200th document of each source goes to validation (val.bin, plus val_fineweb.bin and val_edu.bin).
    Documents are tokenized in batches of 10,000, in a second thread while the next batch is chosen;
    writing stops after the batch that takes train.bin past target_tokens. The order of the documents
    written is saved in doc_order.tsv.gz."""
    import gzip
    import queue
    import threading

    names = list(MIX)
    if os.path.exists(os.path.join(cfg.data_dir, "manifest.json")):
        print("manifest.json exists, skipping tokenization")
        return
    paths = {s: os.path.join(cfg.data_dir, f"{s}.bin") for s in ["train", "val"] + [f"val_{n}" for n in names]}
    eot = tok.token_to_id(EOT)
    assert tok.get_vocab_size() < 2**16, "token ids are stored as uint16"
    stop = threading.Event()
    queues = {n: queue.Queue(maxsize=8) for n in names}
    for n in names:
        threading.Thread(target=read_source, args=(n, queues[n], stop), daemon=True).start()

    files = {s: open(p, "wb") for s, p in paths.items()}
    order = gzip.open(os.path.join(cfg.data_dir, "doc_order.tsv.gz"), "wt")
    tokens = {f"{s}_{n}": 0 for s in ("train", "val") for n in names}
    docs_written = {n: 0 for n in names}
    last_file = {}
    done = threading.Event()
    batches = queue.Queue(maxsize=2)
    bar = tqdm(total=int(target_tokens), unit=" tok", unit_scale=True, desc="tokenize")

    def writer():
        """Tokenizes and writes batches in the order they were chosen; ignores any after the target is reached."""
        while (batch := batches.get()) is not None:
            if done.is_set():
                continue
            before = sum(tokens[f"train_{n}"] for n in names)
            for (n, split, doc_id, path, _), enc in zip(batch, tok.encode_batch([b[4] for b in batch])):
                ids = np.array(enc.ids + [eot], dtype=np.uint16).tobytes()
                files[split].write(ids)
                if split == "val":
                    files[f"val_{n}"].write(ids)
                tokens[f"{split}_{n}"] += len(enc.ids) + 1
                docs_written[n] += 1
                last_file[n] = path
            order.write("".join(f"{n}\t{doc_id}\t{split}\n" for n, split, doc_id, _, _ in batch))
            total = sum(tokens[f"train_{n}"] for n in names)
            bar.update(total - before)
            if total >= target_tokens:
                done.set()

    w = threading.Thread(target=writer)
    w.start()
    chunk = {n: None for n in names}                     # the current row group of each source and where we are in it
    pos = {n: 0 for n in names}
    balance = {n: 0 for n in names}                      # dataset token counts, used to choose the next source
    docs_used = {n: 0 for n in names}
    skipped, seen, batch = 0, set(), []
    while not done.is_set():
        n = min(names, key=lambda k: (balance[k], names.index(k)))
        if chunk[n] is None or pos[n] == len(chunk[n][1]):
            chunk[n], pos[n] = queues[n].get(), 0
            if chunk[n] is None:
                raise RuntimeError(f"{n} ran out of documents")
        path, ids, texts, counts = chunk[n]
        i = pos[n]
        pos[n] += 1
        if ids[i] in seen:                               # already used from the other source
            skipped += 1
            continue
        text = texts[i].strip()
        if not text:
            continue
        seen.add(ids[i])
        split = "val" if docs_used[n] % cfg.val_every_n_docs == 0 else "train"
        docs_used[n] += 1
        balance[n] += counts[i]
        batch.append((n, split, ids[i], path, text))
        if len(batch) == 10000:
            batches.put(batch)
            batch = []
    batches.put(None)
    w.join()
    stop.set()
    bar.close()
    order.close()
    for f in files.values():
        f.close()
    md5 = lambda name: hashlib.md5(open(os.path.join(cfg.data_dir, "tokenizer", name), "rb").read()).hexdigest()
    manifest = {"sources": {n: {"dataset": MIX[n][0], "version": MIX[n][1], "subset": "sample/100BT",
                                "documents": docs_written[n], "last_file": last_file.get(n)} for n in names},
                "rule": "next document from the source with the smaller sum of the dataset's token_count so far "
                        "(ties: fineweb); files in name order, rows in file order; empty documents and documents "
                        "whose id was already used are skipped; every "
                        f"{cfg.val_every_n_docs}th used document of each source goes to validation; each document "
                        "is followed by <|endoftext|>; documents go in batches of 10,000 and writing stops after the "
                        "batch that takes train tokens past the target",
                "target_train_tokens": int(target_tokens), "tokens": tokens, "duplicates_skipped": skipped,
                "tokenizer_vocab_md5": md5("vocab.json"), "tokenizer_merges_md5": md5("merges.txt")}
    json.dump(manifest, open(os.path.join(cfg.data_dir, "manifest.json"), "w"), indent=2)
    print(json.dumps(manifest["tokens"]), f"duplicates skipped {skipped:,}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["openwebtext", "fineweb-mix"], default="openwebtext")
    p.add_argument("--gb", type=float, default=DataConfig.target_gb, help="GB of OpenWebText text to download")
    p.add_argument("--tokens", type=float, default=DataConfig.mix_tokens, help="fineweb-mix: training tokens to write")
    p.add_argument("--data-dir", default=DataConfig.data_dir)
    args = p.parse_args()
    cfg = DataConfig(data_dir=args.data_dir, target_gb=args.gb)
    if args.source == "fineweb-mix":
        # Uses the tokenizer already in data/tokenizer/ (seedling-124m-gpt2's), so every model shares one vocabulary
        write_mix_token_files(cfg, load_tokenizer(cfg.data_dir), args.tokens)
    else:
        text_path = download(cfg)
        tok = train_tokenizer(cfg, text_path)
        write_token_files(cfg, text_path, tok)
