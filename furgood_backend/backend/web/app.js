// FurGood donor wall: reads the feed API and builds the page. No build step, no framework.
"use strict";

const API = "/api/v1";
const wall = document.getElementById("wall");
const lede = document.getElementById("hero-lede");
const tpl = document.getElementById("card-tpl");
const story = document.getElementById("story");
const storyBody = document.getElementById("story-body");

const money = (n, currency) => {
  const sym = currency === "MYR" ? "RM" : currency;
  return `${sym} ${Math.round(n).toLocaleString("en-MY")}`;
};
const days = (d) => Math.max(1, Math.round(d));

function age(months) {
  if (months < 12) return `${months} month${months === 1 ? "" : "s"} old`;
  const y = Math.floor(months / 12);
  return `${y} year${y === 1 ? "" : "s"} old`;
}

function displayName(name, quantity) {
  const real = name && name !== "Unnamed";
  if (real) return name;
  return quantity > 1 ? `A litter of ${quantity}` : "Still unnamed";
}

function speciesWord(species, quantity) {
  if (quantity > 1) return `${quantity} ${species === "cat" ? "kittens" : "puppies"}`;
  return species === "cat" ? "Cat" : "Dog";
}

// Small DOM helper: text only, never HTML, so API text can't inject markup.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("data-") || k.startsWith("aria-")) node.setAttribute(k, v);
    else node[k] = v;
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

function photoOrPlaceholder(figure, url, alt) {
  figure.replaceChildren();
  if (url) {
    figure.classList.remove("is-empty");
    figure.append(el("img", { src: url, alt, loading: "lazy", decoding: "async" }));
  } else {
    figure.classList.add("is-empty");
    figure.append(el("figcaption", { text: "No photos yet. Listings without photos wait longer." }));
  }
}

function renderCard(item, i) {
  const node = tpl.content.firstElementChild.cloneNode(true);
  const name = displayName(item.name, item.quantity);
  node.style.setProperty("--i", String(i + 4));
  node.dataset.long = String(item.expected_days > 100);
  if (i === 0) node.classList.add("is-featured");

  node.querySelector(".plate-n").textContent = String(i + 1);
  photoOrPlaceholder(node.querySelector(".arch"), item.photo_url, `Photo of ${name}`);
  node.querySelector(".days-n").textContent = String(days(item.expected_days));
  node.querySelector(".days").setAttribute("aria-label", item.expected_days_text);
  node.querySelector(".name").textContent = name;
  node.querySelector(".meta").textContent =
    `${speciesWord(item.species, item.quantity)} · ${age(item.age_months)} · ${item.shelter}`;

  const gap = node.querySelector(".gap");
  gap.append(el("strong", { text: money(item.funding_gap, item.currency) }),
             " covers their expected stay");

  const open = node.querySelector(".open");
  open.textContent = `Read ${item.name && item.name !== "Unnamed" ? item.name + "’s" : "their"} story`;
  open.addEventListener("click", () => openStory(item.pet_id));
  return node;
}

function notice(title, body) {
  wall.replaceChildren(el("div", { class: "notice reveal" },
    el("h2", { text: title }), body));
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

async function loadWall(species = "") {
  wall.setAttribute("aria-busy", "true");
  try {
    const q = new URLSearchParams({ limit: "100" });
    if (species) q.set("species", species);
    const feed = await getJSON(`${API}/feed?${q}`);
    if (!feed.length) {
      const p = el("p", {}, "No one is listed yet. With the server running, load demo pets with ",
                   el("code", { text: "python -m app.seed" }), ".");
      notice(species ? `No ${species}s waiting right now` : "The wall is empty", p);
    } else {
      wall.replaceChildren(...feed.map(renderCard));
    }
    if (!species) updateHero(feed);
  } catch (err) {
    notice("Couldn’t reach the shelter feed", el("p", { text: `The API answered: ${err.message}.` }));
  } finally {
    wall.setAttribute("aria-busy", "false");
  }
}

function updateHero(feed) {
  if (!feed.length) {
    lede.textContent = "Nobody is waiting on the wall yet.";
    return;
  }
  const animals = feed.reduce((n, f) => n + f.quantity, 0);
  const total = feed.reduce((n, f) => n + f.funding_gap, 0);
  const longest = Math.max(...feed.map((f) => f.expected_days));
  lede.replaceChildren(
    el("strong", { text: String(animals) }), " animals are waiting in shelters. Together their stays will cost about ",
    el("strong", { text: money(total, feed[0].currency) }),
    ", and the longest wait is expected to run ",
    el("strong", { text: `${days(longest)} days` }), ".");
}

// ---------- Story dialog ----------
async function openStory(petId) {
  storyBody.replaceChildren(el("div", { class: "story-text" }, el("p", { text: "Loading…" })));
  story.showModal();
  let pet;
  try {
    pet = await getJSON(`${API}/pets/${petId}`);
  } catch (err) {
    storyBody.replaceChildren(el("div", { class: "story-text" },
      el("p", { text: `Couldn’t load this pet (${err.message}).` })));
    return;
  }
  const s = pet.score;
  const name = displayName(pet.name, pet.quantity);
  const species = pet.type === 2 ? "cat" : "dog";

  // Gallery
  const main = el("figure", { class: "gallery-main" });
  const thumbs = el("div", { class: "thumbs" });
  const show = (url, idx) => {
    main.replaceChildren(el("img", { src: url, alt: `Photo ${idx + 1} of ${name}` }));
    thumbs.querySelectorAll(".thumb").forEach((t, j) => t.setAttribute("aria-current", String(j === idx)));
  };
  pet.photo_urls.forEach((url, idx) => {
    const b = el("button", { type: "button", class: "thumb", "aria-label": `Show photo ${idx + 1}` },
                 el("img", { src: url, alt: "", loading: "lazy" }));
    b.addEventListener("click", () => show(url, idx));
    thumbs.append(b);
  });
  if (pet.photo_urls.length) show(pet.photo_urls[0], 0);
  else main.append(el("figcaption", { class: "sr-only", text: "No photos yet" }));
  const gallery = el("div", { class: "gallery" }, main, pet.photo_urls.length > 1 ? thumbs : null);

  // Text
  const text = el("div", { class: "story-text" },
    el("h2", { id: "story-name", text: name }),
    el("p", { class: "meta", text: `${speciesWord(species, pet.quantity)} · ${age(pet.age)} · ${pet.shelter}` }));

  if (s) {
    text.append(
      el("p", { class: "days", "aria-label": s.expected_days_text },
        el("span", { class: "days-n", text: String(days(s.expected_days)) }),
        el("span", { class: "days-unit" }, "days", el("br"), "in care")),
      el("span", { class: "speed", text: `Likely outcome: ${s.speed_label}` }));
  }
  if (pet.description) text.append(el("p", { class: "story-desc", text: pet.description }));

  if (s && s.drivers.length) {
    text.append(el("h3", { class: "story-h", text: "What shapes the wait" }),
      el("ul", { class: "drivers" }, ...s.drivers.map((d) =>
        el("li", { class: "driver", "data-effect": d.effect },
          el("b", { text: d.effect === "longer stay" ? "↑" : "↓" }),
          `${d.factor[0].toUpperCase()}${d.factor.slice(1)}: ${d.effect}`))));
  }

  if (s) {
    const qty = pet.quantity > 1 ? ` × ${pet.quantity} animals` : "";
    text.append(el("h3", { class: "story-h", text: "The bill for their stay" }),
      el("p", { class: "bill" },
        `${money(s.daily_cost, s.currency)} a day × ${s.expected_days.toFixed(1)} days${qty}`,
        el("span", { class: "total", text: `= ${money(s.funding_gap, s.currency)}` })));
  }

  storyBody.replaceChildren(gallery, text);
}

// Click on the backdrop closes the dialog
story.addEventListener("click", (e) => { if (e.target === story) story.close(); });

// ---------- Filters ----------
document.querySelectorAll(".filter").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    loadWall(btn.dataset.species);
  });
});

getJSON("/health")
  .then((h) => { document.getElementById("model-version").textContent = h.los_model; })
  .catch(() => { document.getElementById("model-version").textContent = "model unavailable"; });

loadWall();
