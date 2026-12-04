# Download the R192Fast weights

The seven GGUF shards occupy 208,675,330,432 bytes (194.34 GiB). The `weights-v1` release consists of 199 parts, each at most 1 GiB. The download becomes available when all parts have been verified and the release is public. You need Python 3.9 or newer, OpenSSH 8.2 or newer, and a Linux or macOS filesystem that supports hard links. [Releases](https://github.com/r3352/Ergo-R192Fast-2x-DGX-Spark/releases) · [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas)

From the repository root, pick a destination with at least 195 GiB free and run the downloader.

```sh
python3 weights/download.py --tag weights-v1 ~/models/R192Fast
```

The downloader writes directly into the destination, fetching three shards at a time by default. Rerun the same command after an interruption. It checks completed parts, resumes partial transfers, verifies each assembled GGUF, and places the original `MODEL-LICENSE.md` beside the weights. Existing GGUFs are checked before reuse. To reduce concurrent downloads, add `--jobs 1`. [Model license](../MODEL-LICENSE.md)

Give your inference server the first shard, `Ergo-R192Fast-Q4K-Q5Kout-00001-of-00007.gguf`. Keep all seven shards in the same directory.

## Offline installation and verification

If you already have all 199 release parts in a separate directory, supply its path in place of the release tag.

```sh
python3 weights/download.py --assets /path/to/release-parts ~/models/R192Fast
```

Check a completed installation, including its Amazon license, without network access.

```sh
python3 weights/download.py --verify-only ~/models/R192Fast
```

The downloader authenticates `parts.json` against the included Ed25519 public key. Each record carries a part name, byte offset, length, and SHA-256. The seven assembled SHA-256 values must also match the original `weights.sha256`. The release signing key fingerprint is `SHA256:COmIQFhQVQ1at0s5Q98DFbDK2ciuTPZGLzGRZOGd5Ow`.

To check the detached signature directly from the repository root, run the following command.

```sh
ssh-keygen -Y verify -f weights/allowed_signers -I r192fast-release \
  -n ergo-r192fast-weights -s weights/parts.json.sig < weights/parts.json
```
