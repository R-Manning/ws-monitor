// assets/clientside.js
(function () {
  var lastCompact;
  function compact() {
    return Math.max(document.documentElement.clientWidth || 0, window.innerWidth || 0) < 768;
  }
  function updateCompact() {
    var current = compact();
    if (current !== lastCompact) {
      lastCompact = current;
      window.dash_clientside.set_props("ui-flags", { data: { compact: current } });
    }
  }
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    ui: {
      detectCompact: function () {
        if (lastCompact === undefined) {
          window.addEventListener("resize", updateCompact);
          window.addEventListener("orientationchange", updateCompact);
        }
        lastCompact = compact();
        return { compact: lastCompact };
      }
    }
  });
})();

// The Pi accepts one answer per offer, with all ICE candidates in that answer.
(function () {
  var active = null;
  var retryCount = 0;
  var retryTimer = null;
  var video;
  var status;
  var playButton;

  function setStatus(message) {
    status.textContent = message;
  }

  function setDeadline(attempt, message, timeoutMs) {
    clearTimeout(attempt.timer);
    attempt.timer = setTimeout(function () {
      retry(attempt, message);
    }, timeoutMs);
  }

  function retry(attempt, message) {
    if (active !== attempt) return;
    active = null;
    clearTimeout(attempt.timer);
    if (attempt.cancelGathering) attempt.cancelGathering();
    if (attempt.controller) attempt.controller.abort();
    attempt.peer.close();
    video.srcObject = null;
    playButton.hidden = true;

    retryCount += 1;
    setStatus(message + " Retrying…");
    retryTimer = setTimeout(function () {
      retryTimer = null;
      connect();
    }, Math.min(3000 * retryCount, 15000));
  }

  function waitForIce(attempt) {
    var peer = attempt.peer;
    if (peer.iceGatheringState === "complete") return Promise.resolve();

    return new Promise(function (resolve, reject) {
      function cleanup() {
        peer.removeEventListener("icegatheringstatechange", checkState);
        attempt.cancelGathering = null;
      }

      function checkState() {
        if (peer.iceGatheringState === "complete") {
          cleanup();
          resolve();
        }
      }

      attempt.cancelGathering = function () {
        cleanup();
        reject(new Error("Connection attempt ended"));
      };
      peer.addEventListener("icegatheringstatechange", checkState);
      checkState();
    });
  }

  function requestJson(attempt, url, options) {
    if (attempt.controller) options.signal = attempt.controller.signal;
    return fetch(url, options).then(function (response) {
      if (!response.ok) throw new Error("Signaling request failed");
      return response.json();
    }).then(function (body) {
      if (body.error) throw new Error("Signaling request failed");
      return body;
    });
  }

  function markPlaying(attempt) {
    if (!attempt || !attempt.playRequests || video.srcObject !== attempt.stream) return;
    attempt.playing = true;
    clearTimeout(attempt.timer);
    retryCount = 0;
    playButton.hidden = true;
    setStatus("Live");
  }

  function play(attempt) {
    var playRequest = ++attempt.playRequests;
    playButton.hidden = false;
    setStatus("Starting video…");
    setDeadline(attempt, "Video playback timed out.", 10000);

    function handlePlaybackFailure(error) {
      if (active !== attempt || playRequest !== attempt.playRequests || attempt.playing) return;
      if (error && error.name === "NotAllowedError") {
        clearTimeout(attempt.timer);
        retryCount = 0;
        playButton.hidden = false;
        setStatus("Tap Play to start the camera.");
      } else {
        retry(attempt, "Camera video could not play.");
      }
    }

    try {
      // The playing event also handles Silk builds where play() returns no promise.
      var result = video.play();
      if (result && typeof result.catch === "function") {
        result.catch(handlePlaybackFailure);
      }
    } catch (error) {
      handlePlaybackFailure(error);
    }
  }

  function maybePlay(attempt) {
    if (active !== attempt || !attempt.answered || !attempt.stream || attempt.playRequests) return;
    var peer = attempt.peer;
    var connected = typeof peer.connectionState === "string"
      ? peer.connectionState === "connected"
      : peer.iceConnectionState === "connected" || peer.iceConnectionState === "completed";
    if (connected) play(attempt);
  }

  function connect() {
    if (active || document.hidden) return;
    if (typeof RTCPeerConnection !== "function") {
      setStatus("This browser doesn't support the camera connection.");
      return;
    }

    var peer;
    try {
      peer = new RTCPeerConnection({ iceServers: [] });
    } catch (error) {
      setStatus("This browser couldn't start the camera connection.");
      return;
    }
    var attempt = {
      peer: peer,
      controller: typeof AbortController === "function" ? new AbortController() : null,
      failureMessage: "Camera offer failed.",
      playRequests: 0
    };
    active = attempt;
    setStatus("Connecting to camera…");
    setDeadline(attempt, "Camera offer timed out.", 30000);

    peer.ontrack = function (event) {
      if (active !== attempt || event.track.kind !== "video") return;
      video.srcObject = event.streams[0] || new MediaStream([event.track]);
      attempt.stream = video.srcObject;
      maybePlay(attempt);
    };

    function onConnectionChange() {
      if (active !== attempt) return;
      var state = peer.connectionState || peer.iceConnectionState;
      if (state === "failed" || state === "disconnected" || state === "closed") {
        retry(attempt, "Camera connection lost.");
      } else {
        maybePlay(attempt);
      }
    }

    peer.onconnectionstatechange = onConnectionChange;
    peer.oniceconnectionstatechange = onConnectionChange;

    requestJson(attempt, "/webrtc/offer", { method: "POST" }).then(function (offer) {
      if (active !== attempt) return;
      attempt.failureMessage = "Camera negotiation failed.";
      setDeadline(attempt, "Camera negotiation timed out.", 10000);
      return peer.setRemoteDescription(offer).then(function () {
        if (active === attempt) return peer.createAnswer();
      }).then(function (answer) {
        if (active === attempt) return peer.setLocalDescription(answer);
      }).then(function () {
        if (active !== attempt) return;
        setDeadline(attempt, "Camera network setup timed out.", 5000);
        return waitForIce(attempt);
      }).then(function () {
        if (active !== attempt) return;
        attempt.failureMessage = "Camera answer failed.";
        setDeadline(attempt, "Camera answer timed out.", 10000);
        return requestJson(attempt, "/webrtc/answer", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sdp: peer.localDescription.sdp,
            type: peer.localDescription.type,
            pc_id: offer.pc_id
          })
        }).then(function () {
          if (active !== attempt) return;
          attempt.answered = true;
          setDeadline(attempt, "Camera media connection timed out.", 15000);
          maybePlay(attempt);
        });
      });
    }).catch(function () {
      retry(attempt, attempt.failureMessage);
    });
  }

  function init() {
    video = document.getElementById("video");
    status = document.getElementById("camera-status");
    playButton = document.getElementById("camera-play");
    if (!video || !status || !playButton) {
      setTimeout(init, 200);
      return;
    }

    video.setAttribute("playsinline", "");
    video.addEventListener("playing", function () { markPlaying(active); });
    playButton.addEventListener("click", function () {
      if (active && !playButton.hidden) play(active);
    });
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && retryTimer === null) connect();
    });
    connect();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
