# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/pburkhalter/parakeet-wyoming-stt/security/advisories/new)
of this repository, not in a public issue. Include the version (image digest if you have it), what you observed and
how to reproduce it. You should get an answer within a week.

Do not attach recordings of real people's voices to a report; a synthetic or public test clip is enough.

## Supported versions

Only the latest release gets fixes.

## Deployment: what the service does not protect

- **Wyoming has no authentication and no encryption.** That is the protocol, not a bug of this service. Anyone who
  can reach the Wyoming port (`STT_PORT`, default 10300) can send audio and read the transcript; anyone who can
  reach the recording port (`STT_RECORD_PORT`) can also make the service store audio on disk. Publish these ports
  only on a trusted LAN address, never on the internet, a VPN or an overlay network shared with other people.
- **The HTTP API has no authentication either.** Keep `STT_HTTP_PORT` on an internal network, or put an
  authenticating reverse proxy in front of it.
- Recordings (`STT_RECORD_DIR`) are personal data: voices and what was said. The service writes them 0640 in folders
  2750 and deletes day folders after `STT_RECORD_KEEP_DAYS`; access to the folder and its backups is up to you.

## Scope

In scope: the service in this repository (Wyoming and HTTP handling, audio decoding, the recording path, the
end-of-turn logic), the image as built by the release workflow, and the CI and release workflows.

Out of scope: parakeet.cpp, ggml, onnxruntime, Mesa and the other bundled components (report those upstream; we
update the pins), the models, and deployments that expose the ports against the advice above.

## What the image does to limit damage

- Runs as a non-root user (568) and works with `--cap-drop ALL`, `no-new-privileges` and a read-only root file
  system; only `/tmp` must be writable (and `STT_RECORD_DIR` if you record).
- Bounds every input: Wyoming event and payload sizes, HTTP body size, number and size of form parts, audio length;
  idle connections are closed; a hung inference ends the process so the container restarts.
- Pins everything it installs: the base image by digest, Debian packages by a snapshot.debian.org date, the
  parakeet.cpp release library and every Python wheel by sha256. CI pins every GitHub Action by commit SHA.
- Release images are pushed by digest, carry an SBOM and SLSA provenance, and are signed keyless with cosign by the
  release workflow (see "Verify the image" in the README).
