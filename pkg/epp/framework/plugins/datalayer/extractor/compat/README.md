# Compatibility Extractor

**Type:** `compat-extractor`

Publishes the compatibility of each endpoint for one kind of transferred data, such as
encoder cache or KV cache, as a `Compat` attribute.
Enable this Alpha plugin with `--allow-experimental-plugins=true`.

## What it does

On each endpoint add or update event, reads the pod labels of each entry in `keys`
and stores one `Compat` attribute for each entry on the endpoint. See the
[Compatibility Attributes](../../attribute/compat/README.md) documentation for the
fields.

- The label named by `keyLabel` holds the compatibility key of the pod.
- Each label `<acceptLabelPrefix><key>` with the value `true` adds `<key>` to the
  keys the pod accepts.

One entry covers one kind of data. A consumer selects an attribute by its
`attributeKey` and by the name of the extractor instance.

For each entry, the extractor also tracks the endpoints that carry the key label,
updated on each endpoint add, update or delete event. `ec-compat-filter` reads from
it whether a key is in use in the pool.

The extractor does not set the labels: the deployment sets them, in the pod template
or with a tool that patches the labels. Give pods the same key when they agree on
everything the transfer depends on, such as the model and the model server version.

## Attributes produced

- One `Compat` for each entry in `keys`, stored at the entry's `attributeKey`,
  qualified by the instance name, on each endpoint, also on an endpoint without the
  key label.

## Configuration

| Parameter | Required | Default | Description                                                    |
|-----------|----------|---------|----------------------------------------------------------------|
| `keys`    | yes      |         | List of compatibility keys to publish. Must have one entry or more. |

Each entry in `keys`:

| Field               | Required | Default | Description                                                                                 |
|---------------------|----------|---------|---------------------------------------------------------------------------------------------|
| `attributeKey`      | yes      |         | Name of the `Compat` attribute. Unique in the instance.                                     |
| `keyLabel`          | yes      |         | Pod label holding the compatibility key.                                                    |
| `acceptLabelPrefix` | no       | empty   | Prefix of the pod labels that list accepted keys. Empty means no label lists accepted keys. |

**Configuration Example:**
```yaml
plugins:
  - type: compat-extractor
    parameters:
      keys:
        - attributeKey: ec-compat
          keyLabel: llm-d.ai/ec-compat-key
          acceptLabelPrefix: accept.ec-compat.llm-d.ai/
        - attributeKey: kv-compat
          keyLabel: llm-d.ai/kv-compat-key
          acceptLabelPrefix: accept.kv-compat.llm-d.ai/
  - type: ec-compat-filter
```

`ec-compat-filter` reads the attribute `ec-compat` of the instance named
`compat-extractor` by default.

## Limitations

- `kv-compat-filter` and `kv-compat-pd-decider` read the pod labels directly and do
  not read a `Compat` attribute.
- The key is not derived from the model server. A pod labelled with the wrong key can
  still be paired with an incompatible one.
