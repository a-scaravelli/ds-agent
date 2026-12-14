/* The flow diagram of the Live tab: refetches the steps when the run emits an event (over the existing event stream)
   and a click or Enter on a step shows its time, model calls and result. The same details are in the server-rendered
   page, so it works without JavaScript. */
(function () {
  "use strict";

  var diagram = document.getElementById("flow-diagram");
  if (!diagram) { return; }
  var flowUrl = diagram.getAttribute("data-flow-url");
  var timelineUrl = flowUrl.replace(/\/flow$/, "/timeline");
  var timer = null;

  diagram.addEventListener("click", function (event) {
    var button = event.target.closest(".flow-btn");
    if (!button) { return; }
    var detail = document.getElementById(button.getAttribute("aria-controls"));
    var open = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", open ? "false" : "true");
    if (detail) { detail.hidden = open; }
    var step = button.closest(".flow-step");
    if (step) { step.classList.toggle("is-open", !open); }
  });

  function apply(data) {
    data.steps.forEach(function (s) {
      var li = diagram.querySelector('[data-step="' + s.key + '"]');
      if (!li) { return; }
      li.className = "flow-step flow-" + s.state + (li.querySelector('.flow-btn[aria-expanded="true"]') ? " is-open" : "");
      if (s.current) { li.setAttribute("aria-current", "step"); } else { li.removeAttribute("aria-current"); }
      li.querySelector(".flow-icon").textContent = s.icon;
      li.querySelector(".flow-words").textContent = s.words;
      ["time", "calls", "result"].forEach(function (k) {
        var dd = li.querySelector('[data-d="' + k + '"]');
        if (dd) { dd.textContent = s.details[k]; }
      });
    });
  }

  function refresh() {
    fetch(flowUrl, { credentials: "same-origin" }).then(function (r) { return r.json(); })
      .then(function (j) { apply(j.data); }).catch(function () {});
    fetch(timelineUrl, { credentials: "same-origin" }).then(function (r) { return r.json(); }).then(function (j) {
      var now = document.querySelector("[data-now]"), next = document.querySelector("[data-next]");
      if (now) { now.textContent = j.data.now; }
      if (next) { next.textContent = j.data.next; }
    }).catch(function () {});
  }

  document.addEventListener("cockpit:event", function () {
    if (timer) { clearTimeout(timer); }
    timer = setTimeout(refresh, 400);  // debounced: a burst of events is one refetch
  });
  document.addEventListener("cockpit:run", function () { if (timer) { clearTimeout(timer); } timer = setTimeout(refresh, 400); });
})();
