const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

const source = readFileSync(join(__dirname, "../src/assets/clientside.js"), "utf8");
const flush = () => new Promise(resolve => setImmediate(resolve));

function setup({ pauseOffer = false, gathering = "gathering", play, legacy = false } = {}) {
  const peers = [];
  const answerPosts = [];
  const offers = [];
  const timers = new Map();
  let nextTimer = 0;

  class Element extends EventTarget {
    setAttribute() {}
  }
  const video = new Element();
  video.play = play || (() => {
    video.dispatchEvent(new Event("playing"));
    return Promise.resolve();
  });
  const status = new Element();
  const button = new Element();
  button.hidden = true;
  const elements = { video, "camera-status": status, "camera-play": button };

  class Peer extends EventTarget {
    constructor() {
      super();
      if (!legacy) this.connectionState = "new";
      this.iceConnectionState = "new";
      this.iceGatheringState = gathering;
      peers.push(this);
    }
    async setRemoteDescription(offer) { this.offer = offer; }
    async createAnswer() { return { type: "answer", sdp: "v=0\r\n" }; }
    async setLocalDescription(answer) {
      this.localDescription = answer;
      if (this.iceGatheringState === "complete") this.completeGathering();
    }
    completeGathering() {
      this.localDescription.sdp = "v=0\r\na=candidate:test\r\n";
      this.iceGatheringState = "complete";
      this.dispatchEvent(new Event("icegatheringstatechange"));
    }
    connectMedia() {
      this.ontrack({ track: { kind: "video" }, streams: [{}] });
      if (legacy) {
        this.iceConnectionState = "completed";
        this.oniceconnectionstatechange();
      } else {
        this.connectionState = "connected";
        this.onconnectionstatechange();
      }
    }
    close() {
      this.closed = true;
      this.connectionState = "closed";
      this.onconnectionstatechange();
    }
  }

  const response = body => Promise.resolve({ ok: true, json: async () => body });
  const document = Object.assign(new EventTarget(), {
    readyState: "complete", getElementById: id => elements[id],
    documentElement: { clientWidth: 0 },
  });
  const window = Object.assign(new EventTarget(), { innerWidth: 400 });
  runInNewContext(source, {
    window,
    document,
    RTCPeerConnection: Peer,
    AbortController,
    setTimeout(callback, ms) {
      timers.set(++nextTimer, { callback, ms });
      return nextTimer;
    },
    clearTimeout(id) { timers.delete(id); },
    fetch(url, options) {
      if (url === "/webrtc/offer") {
        assert.equal(options.method, "POST");
        const pc_id = "offer-" + (offers.length + 1);
        return new Promise(resolve => {
          const finish = () => resolve(response({ type: "offer", pc_id }));
          offers.push(finish);
          if (!pauseOffer) finish();
        });
      }
      assert.equal(url, "/webrtc/answer");
      answerPosts.push(JSON.parse(options.body));
      return response({ ok: true });
    }
  });

  function expire(ms) {
    const entry = Array.from(timers).find(([, timer]) => timer.ms === ms);
    assert.ok(entry, "Expected a " + ms + "ms timer");
    timers.delete(entry[0]);
    entry[1].callback();
  }

  return { peers, answerPosts, offers, expire, button, status, timers, document, window };
}

test("posts the answer once with the candidates gathered after setLocalDescription", async () => {
  const app = setup();
  await flush();
  assert.equal(app.answerPosts.length, 0);

  app.peers[0].completeGathering();
  app.peers[0].completeGathering(); // Duplicate events must not duplicate the answer.
  await flush();
  assert.deepEqual(app.answerPosts, [{
    sdp: "v=0\r\na=candidate:test\r\n", type: "answer", pc_id: "offer-1"
  }]);
});

test("posts immediately if candidate gathering already completed", async () => {
  const app = setup({ gathering: "complete" });
  await flush();
  assert.equal(app.answerPosts.length, 1);
  assert.match(app.answerPosts[0].sdp, /a=candidate:/);
});

test("a gathering timeout closes the peer and retries with a fresh offer", async () => {
  const app = setup();
  await flush();
  app.expire(5000);
  assert.equal(app.peers[0].closed, true);
  assert.match(app.status.textContent, /network setup timed out/);
  app.peers[0].completeGathering();
  await flush();
  assert.equal(app.answerPosts.length, 0);
  assert.equal(app.timers.size, 1);

  app.expire(3000);
  await flush();
  app.peers[1].completeGathering();
  await flush();
  assert.deepEqual(app.answerPosts.map(post => post.pc_id), ["offer-2"]);
});

test("a late response from the old offer cannot affect the replacement peer", async () => {
  const app = setup({ pauseOffer: true, gathering: "complete" });
  app.expire(30000);
  app.expire(3000);
  app.offers[0]();
  await flush();
  assert.equal(app.peers[1].offer, undefined);
  assert.equal(app.answerPosts.length, 0);

  app.offers[1]();
  await flush();
  assert.deepEqual(app.answerPosts.map(post => post.pc_id), ["offer-2"]);
});

test("legacy ICE events can start playback and show Live", async () => {
  const app = setup({ legacy: true, gathering: "complete" });
  await flush();
  app.peers[0].connectMedia();
  assert.equal(app.status.textContent, "Live");
  assert.equal(app.timers.size, 0);
});

test("blocked autoplay shows Play and the same connection can play on tap", async () => {
  let plays = 0;
  const blocked = new Error("Blocked by autoplay policy");
  blocked.name = "NotAllowedError";
  const app = setup({ gathering: "complete", play() {
    plays += 1;
    if (plays === 1) return Promise.reject(blocked);
    this.dispatchEvent(new Event("playing"));
    return Promise.resolve();
  } });
  await flush();
  app.peers[0].connectMedia();
  await flush();
  assert.equal(app.button.hidden, false);
  assert.match(app.status.textContent, /Tap Play/);
  assert.equal(app.timers.size, 0);

  app.button.dispatchEvent(new Event("click"));
  assert.equal(app.status.textContent, "Live");
  assert.equal(app.button.hidden, true);
  assert.equal(app.answerPosts.length, 1);
});


test("a failed connection waits for a hidden tab to become visible", async () => {
  const app = setup({ pauseOffer: true });
  app.document.hidden = true;
  app.expire(30000);
  app.expire(3000);
  assert.equal(app.offers.length, 1);
  app.document.hidden = false;
  app.document.dispatchEvent(new Event("visibilitychange"));
  assert.equal(app.offers.length, 2);
});

test("rotation updates the compact layout only when the breakpoint changes", () => {
  const { window } = setup();
  const updates = [];
  window.dash_clientside.set_props = (id, props) => updates.push([id, props.data.compact]);
  assert.equal(window.dash_clientside.ui.detectCompact().compact, true);
  window.innerWidth = 900;
  window.dispatchEvent(new Event("resize"));
  window.dispatchEvent(new Event("orientationchange"));
  assert.deepEqual(updates, [["ui-flags", false]]);
});
