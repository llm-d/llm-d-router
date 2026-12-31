# Compatibility Attributes

This package defines the data structure for the transfer compatibility of an
endpoint, used by plugins that pair an endpoint that writes data, such as encoder
cache or KV cache, with the endpoint that reads it.

## `Compat`

Carries the compatibility of an endpoint for one kind of transferred data. Written on
each endpoint add or update event. `compat-extractor` writes one `Compat` attribute
for each configured key, so an endpoint can carry one per kind of data.

- **Key**: `DataKey(attributeKey, producerName)`: the `attributeKey` configured on
  `compat-extractor`, qualified by the name of the producer instance.
- **Fields**:
  - `Key`: Identifies the format of the data the endpoint writes and reads. Endpoints
    with equal keys can exchange the data. Empty when the endpoint carries no key.
  - `Accepts`: The keys of the writing endpoints whose data the endpoint reads in
    addition to its own key.

An endpoint can read the data of a writing endpoint when both carry a key and either
the keys are equal or the reading endpoint accepts the key of the writing endpoint
(`CanRead`).

## Producers

The following plugins produce this attribute:

- **[`compat-extractor`](../../extractor/compat/README.md)** (Data Layer): Sets the
  `Compat` attributes from pod labels.

## Consumers

The following plugins consume this attribute:

- **[`ec-compat-filter`](../../../scheduling/profilehandler/disagg/README.md#eccompatfilter)**
  (Scheduling): Keeps the candidates that can exchange encoder cache with the
  endpoints picked earlier in the scheduling cycle.
