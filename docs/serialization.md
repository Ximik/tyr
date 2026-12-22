# Weights and serialization

How tensors get from files into typed values and back. Everything here is in `Tyr.SafeTensors`, `Tyr.Fetch` and `Tyr.Checkpoint`.

## Files
- The only container is SafeTensors: an 8-byte little-endian header size, a JSON header, the tensor data.
- A header entry gives a tensor's dtype, shape and byte range.
- A header is accepted only if every entry has a known dtype and a byte range of exactly the size its shape and dtype give, inside the data.
- `__metadata__`, if present, must map strings to strings.
- Overlapping byte ranges are rejected, as the format requires.
- Unused bytes between tensors and repeated names are accepted; of a repeated name the last entry counts.
- A header is at most 100 MiB.

## Layouts
`Source.open path` reads the layout from the path by one sign:

| Path | Checkpoint |
| --- | --- |
| a file | that file |
| a directory with `model.safetensors.index.json` | the shards the index lists |
| a directory with `model.safetensors` | that file |
| a directory with both, or with neither | error |

- No other file of a directory is read.
- The index must agree with the shard headers: any tensor in a shard and not in the index, in the index and not in its shard, or in two shards is an error.
- A component in a subdirectory is opened as its own `Source`.
- Opening reads headers only. Nothing is cached between opens.
- `src.contains`, `src.find?`, `src.spec?` and `src.floatingDType` answer from the header.

## Plans
A loader is a plan: a description, made against the header, of the tensors a model needs.

- A loader is a function in `PlanM device`; it reads the header and declares results.
- Declaring a result gives a `Build`: the typed value, available once the plan has run.
- A loader returns the `Build` of its whole model.
- Every problem is recorded and planning continues; nothing is read while planning.
- A `Build` has no value only when its part of the plan recorded an error.
- A `Build` fails only where `admitted` rejects the values a stored tensor holds.

| Declaration | Result |
| --- | --- |
| `tensor name spec` | the stored tensor, required to have that shape and dtype |
| `tensorOf names spec (cast)` | the first name present; with `cast`, converted from its stored dtype |
| `tensorOf? names spec (cast)` | the same, `none` when no name is present |
| `tensorAnyOf names shape` | the first name present, in its stored dtype |
| `zeros spec`, `ones spec`, `eye n dtype` | a constant, read from no file |
| `stack names elem dtype` | stored tensors stacked along a new first axis |
| `step s` | one tensor computed from several inputs |
| `admitted s admit` | the tensor of step `s` as a value of a checked type; an error of `admit` fails the load |
| `vector f`, `array n f`, `dvector f`, `select b x y` | a container of results |
| `expect name spec` | a check against the header; nothing is loaded |
| `abort error` | a recorded error for this part of the plan |

- A `Step` combines its inputs as typed tensors: `f <$> Step.stored a specA <*> Step.zeros specB`.
- A step's inputs are released as soon as its result exists.

## Execution
`execute src device plan` runs a plan.

- All recorded problems are reported together, before any tensor data is read.
- A value rejected by `admitted` is reported after the read.
- A tensor the plan does not use is not read and is not an error.
- Stored tensors are read in batches of about a gibibyte, each batch in one native call.
- `src.load` and `src.loadAs` read one tensor through the same executor.

| Device | How a stored tensor arrives |
| --- | --- |
| CPU, data at a 64-byte boundary | a view of a private mapping of the file |
| CPU, otherwise | a copy |
| CUDA | read into pinned host memory, then transferred without blocking |
| other | read into host memory, then transferred |

- A value update never writes into a view: it copies its destination first.
- A file must not change while a view of it lives.

## Quantized weights
- FP8 in 128×128 blocks: a weight with a second tensor holding the inverse scale of every block.
- An FP8 weight is stored as `Float8E4M3FN`; its scales are real floating; anything else is a plan error.
- `linearOrFP8` and `expertsOrFP8` plan a weight that is either plain or FP8, as the header shows, at the requested dtype.
- An FP8 weight whose shape is not whole blocks is a plan error.
- NVFP4: two 4-bit values per byte, a scale per group of 16, a global scale per matrix.
- `FP8.Blocks` and `NVFP4.Bank` dequantize to any real floating dtype, given the divisibility their blocks need.
- `nvfp4Bank` plans NVFP4 matrices kept packed; `nvfp4Dense` dequantizes them as they are loaded.

## Writing
- `RawTensor.saveSafeTensors path tensors` writes one file; names must be nonempty and distinct.
- The header is padded so the data starts at a 64-byte boundary.
- Tensors whose byte size is a multiple of 64 come first, so each reads back as a view.
- The file is written under a temporary name and renamed.

## Locks
A lock pins files by SHA-256: `{"entries": {key: entry}}`.

| Entry field | Meaning |
| --- | --- |
| `"source": {"huggingface": repo, "revision": commit}` | file `name` is `<hub>/<repo>/resolve/<commit>/<name>` |
| `"source": {"url": url}` | exactly one file, downloaded from `url` |
| `"files": {name: sha256}` | every file of the entry |
| `"unpack": true` | the files are archives; the directory holds their contents |

- A dataset repository is named `datasets/<owner>/<name>`.
- A revision is a full commit hash; there is no default.
- A file name is relative and stays inside the entry's directory.
- An archive is gzip-compressed tar or zip, told apart by its first bytes.
- If everything unpacked lies in one top-level directory, the entry's directory holds what that one holds.
- An archive entry with an absolute name, a `..` component or a link fails the extraction.

## Fetching
`Fetch.fetch dir entry` makes `dir` hold the files of an entry.

- A file appears under its name only after its hash matched.
- `.verified/<name>` records the hash a file was checked against; a verified file is not read again.
- A download interrupted earlier continues where it stopped.
- `select` narrows the entry to a nonempty subset of its file names.
- Files are downloaded on a few parallel connections.
- Concurrent fetches into one directory wait for each other.
- `token?` is presented to the hub only; the library reads no environment variable.
- Redirects are followed by hand: an `Authorization` header goes only to the origin it was given for.
- Server certificates are checked against root certificates compiled into the library.
- A refusal fails at once; a network failure, 429 and 5xx are retried with doubling pauses.
- No other cache is read or written.
- Library functions take every path as an argument; executables supply the defaults.

## Generated records
- `lake exe GenerateSafeTensorsRecord <source> <Namespace>` prints a module with a record type per group of tensors and a plan for each.
- Dotted names form the hierarchy; a uniform run of numeric segments becomes an array.
- A field's type carries the stored shape and dtype.
- The output is kept in the repository.

## Training checkpoints
- A snapshot is a directory published under `.snapshots/`; a `CURRENT` pointer names the latest.
- The pointer is replaced atomically after the snapshot is complete, so a reader never sees a partial one.
- A reader resolves the pointer once and reads one snapshot.
- Earlier snapshots stay readable; they are pruned offline.
- This gives atomic visibility, not durability after power loss.
- A snapshot's tensors are one file, `state.safetensors`.
- A tree of tensors is stored under a root name; a leaf is the tensor `<root>.<path>`.
- A path is written with dots: fields by name, container positions by number, a constructor of a type with several by name.
- The roots are `param`, `optim_mu` and `optim_nu`.
- Loading matches leaves by name against a template, which gives every shape, dtype and device.
- A missing leaf, an extra tensor under the root, a wrong shape or a wrong dtype is an error; all are reported together.
- Reordered fields keep their values; a renamed field is an error.
- `meta.txt` holds the iteration, the optimizer count and the exact bits of the losses.
- `saveParams` writes one tree to `<prefix>.safetensors` outside the snapshot protocol.
