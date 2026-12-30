# Strict Band Selection Policy Plugin

**Type:** `strict-band-selection-policy`

A band selection policy that offers priority bands a dispatch opportunity from highest to lowest priority. The Flow Controller asks it for the order on every dispatch cycle, and dispatches from the first band in that order that is below its usage limit and has a request to give.

This is the default. Flow control injects it when the configuration names no band selection policy, so you do not need to declare it.

## Why Choose This Policy?

- Higher priorities never wait for lower ones: a request of a lower band is dispatched only when no higher band can dispatch.
- It keeps no state and has no parameters to tune.

## Trade-offs

A lower band can starve. As long as a higher band always has requests waiting and the pool is saturated, the lower one gets no turn. [`cross-band-fairness-policy`](crossbandfairness/README.md) bounds this by giving each band a share.

## Configuration

```yaml
plugins:
  - type: strict-band-selection-policy
flowControl:
  bandSelectionPolicyPluginRef: strict-band-selection-policy
```

---

## Related Documentation
- [Cross-Band Fairness Policy](crossbandfairness/README.md)
- [Static Usage Limit Policy](../usagelimits/README.md)
- [Flow Control Overview](../fairness/README.md)
