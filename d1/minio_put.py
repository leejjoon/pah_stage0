# Upload files to the user's MinIO (S3) server and verify them by downloading each object again and comparing sha256.
# Credentials: MINIO_URL, MINIO_ACCESS_KEY, MINIO_SECRET_KEY from ~/.env (never printed).
#   python3 minio_put.py put    <bucket> <prefix> <file> [...]   multipart upload; x-amz-meta-sha256 from <file>.sha256
#                                                                  (computed if absent); the .sha256 sidecar is uploaded too
#   python3 minio_put.py verify <bucket> <prefix> <file> [...]   stream each object back, sha256 it, compare with the sidecar
#   python3 minio_put.py ls     <bucket> [prefix]
# Host python (boto3 1.34 on gh200); no other tools needed.
import hashlib, os, sys, time
import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config


def client():
    env = {}
    for l in open(os.path.expanduser("~/.env")):
        l = l.strip()
        if "=" in l and not l.startswith("#"):
            k, v = l.split("=", 1); env[k.strip()] = v.strip().strip('"').strip("'")
    return boto3.client("s3", endpoint_url=env["MINIO_URL"], aws_access_key_id=env["MINIO_ACCESS_KEY"],
                        aws_secret_access_key=env["MINIO_SECRET_KEY"], region_name="us-east-1",
                        config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}))


TC = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=256 << 20, max_concurrency=8)


def sha_file(p):
    sc = p + ".sha256"
    if os.path.exists(sc):
        return open(sc).read().split()[0]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    open(sc, "w").write(f"{h.hexdigest()}  {os.path.basename(p)}\n")
    return h.hexdigest()


def put(s3, bucket, prefix, files):
    for p in files:
        key = f"{prefix.rstrip('/')}/{os.path.basename(p)}"; h = sha_file(p); n = os.path.getsize(p); t = time.time()
        s3.upload_file(p, bucket, key, ExtraArgs={"Metadata": {"sha256": h}}, Config=TC)
        s3.upload_file(p + ".sha256", bucket, key + ".sha256")
        dt = time.time() - t
        print(f"put {key} {n / 1e9:.2f} GB in {dt:.0f} s ({n / 1e6 / dt:.0f} MB/s)", flush=True)


def verify(s3, bucket, prefix, files):
    bad = 0
    for p in files:
        key = f"{prefix.rstrip('/')}/{os.path.basename(p)}"; h = sha_file(p); t = time.time()
        hd = s3.head_object(Bucket=bucket, Key=key)
        g = hashlib.sha256(); body = s3.get_object(Bucket=bucket, Key=key)["Body"]
        for b in iter(lambda: body.read(1 << 24), b""):
            g.update(b)
        ok = g.hexdigest() == h and hd["ContentLength"] == os.path.getsize(p) and hd["Metadata"].get("sha256") == h
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {key} {hd['ContentLength'] / 1e9:.2f} GB, {time.time() - t:.0f} s", flush=True)
    print("ALL_VERIFIED" if not bad else f"{bad} FAILED", flush=True)
    return bad


if __name__ == "__main__":
    cmd, bucket = sys.argv[1], sys.argv[2]; s3 = client()
    if cmd == "ls":
        pg = s3.get_paginator("list_objects_v2")
        for page in pg.paginate(Bucket=bucket, Prefix=sys.argv[3] if len(sys.argv) > 3 else ""):
            for o in page.get("Contents", []):
                print(f"{o['Size']:>14d}  {o['Key']}")
    elif cmd == "put":
        put(s3, bucket, sys.argv[3], sys.argv[4:])
    elif cmd == "verify":
        sys.exit(verify(s3, bucket, sys.argv[3], sys.argv[4:]) > 0)
