# Peer replication

Read [SYNC-1](invariants.json). Disconnect the peer, fill the queue, drop a delete and reconnect. Distinguish a stale copy aging out on its original expiry from an obsolete value gaining a new lifetime.
