import test from "node:test";
import assert from "node:assert/strict";
import { parseAddress, addressText } from "./remote_address.js";

test("plain host, host:port and user@host:port", () => {
  assert.deepEqual(parseAddress("gpu.example.com"), { host: "gpu.example.com" });
  assert.deepEqual(parseAddress("gpu.example.com:2222"), { host: "gpu.example.com", port: 2222 });
  assert.deepEqual(parseAddress("me@10.0.0.5:22"), { user: "me", host: "10.0.0.5", port: 22 });
});

test("the line a rental site gives is read whole, and the tunnel part is ignored", () => {
  assert.deepEqual(parseAddress("ssh -p 31189 root@ssh4.vast.ai -L 8080:localhost:8080"), { port: 31189, user: "root", host: "ssh4.vast.ai" });
  assert.deepEqual(parseAddress("ssh -i ~/.ssh/k -p 2200 root@h.io"), { key: "~/.ssh/k", port: 2200, user: "root", host: "h.io" });
});

test("nonsense ports are dropped, empty is empty", () => {
  assert.deepEqual(parseAddress("h:99999"), { host: "h", wrongPort: true });
  assert.equal(parseAddress("ssh -p abc root@h").wrongPort, true);
  assert.deepEqual(parseAddress("  "), {});
  assert.equal(addressText({ host: "h", port: 22 }), "h");
  assert.equal(addressText({ host: "h", port: 5 }), "h:5");
});

test("flags that take a value never become the host", () => {
  assert.equal(parseAddress("ssh -D 1080 root@gpu.example.com").host, "gpu.example.com");
  assert.deepEqual(parseAddress("ssh -J bastion.example.com -p 2200 root@10.0.0.7"), { port: 2200, user: "root", host: "10.0.0.7" });
  assert.equal(parseAddress("ssh -F /dev/null root@h.io").host, "h.io");
  assert.equal(parseAddress("ssh -R 9000:localhost:9000 -p 2200 root@h.io").host, "h.io");
});

test("-l names the user and an ssh:// address is read like the others", () => {
  assert.deepEqual(parseAddress("ssh -l ubuntu 203.0.113.9"), { user: "ubuntu", host: "203.0.113.9" });
  assert.deepEqual(parseAddress("ssh://ubuntu@203.0.113.9:2222"), { user: "ubuntu", host: "203.0.113.9", port: 2222 });
});
