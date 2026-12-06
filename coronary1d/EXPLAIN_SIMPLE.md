# How This Program Works (the simple version)

This explains what the code in this folder does, why it sometimes gets the wrong
answer, and what to fix first. No equations unless they help.

---

## 1. The problem we're solving

Your heart has pipes on the outside of it called **coronary arteries**. They feed
the heart muscle itself. Sometimes gunk builds up inside one and makes a narrow
spot — a **stenosis**.

Here's the important thing: **a narrow spot is only dangerous if it actually
starves the muscle behind it.** Some narrow spots look scary on a scan but the
blood gets through fine. Others look mild and are strangling the muscle.

So doctors measure a number called **FFR**:

```
          pressure AFTER the narrow spot
FFR  =  ---------------------------------
          pressure BEFORE the narrow spot
```

If nothing is blocking anything, pressure is the same on both sides, so
**FFR = 1.0**. If the narrow spot is eating pressure, FFR drops.

The rule of thumb doctors use: **FFR ≤ 0.80 means fix it.** Above 0.80, leave it alone.

Normally you measure FFR by threading a wire with a pressure sensor into the
artery. That's surgery. **This program tries to compute the same number from a
picture instead** — no wire, no surgery. That's the whole idea.

---

## 2. The big trick: turn a 3D pipe into a 1D line

Blood sloshing through a bendy, bumpy artery is a genuinely hard 3D problem.
Simulating every swirl takes hours on a big computer.

So we cheat, and the cheat is clever. At each point along the artery, instead of
tracking blood everywhere in the 3D tube, we only keep **two numbers**:

| number | what it means | think of it as |
|---|---|---|
| `A` | how wide the pipe is here (cross-section area) | how fat the hose is |
| `q` | how much blood is flowing past here | how fast water comes out |

That's it. Two numbers at each point along a line. This is why it's called a
**1D model** — we squashed a 3D tube down to a line with numbers on it.

You lose the swirls. You keep the pressure. And **pressure is the only thing FFR
asks about**, so this is a good trade.

---

## 3. The three rules the program enforces

### Rule 1: Blood doesn't vanish

If more blood flows *in* to a spot than flows *out*, the pipe there must be
getting fatter. That's it. That's the whole first equation.

> In the code: `∂A/∂t + ∂q/∂x = 0`

### Rule 2: Blood has momentum, and rubbing slows it down

Blood is heavy, so it doesn't stop instantly — it has momentum. And it drags
against the pipe walls, which costs pressure. Pushing water through a thin straw
is harder than a fat one. Much harder, actually: **halve the radius and it gets
16 times harder.**

That 16× is why narrow spots matter so much, and it's why getting the width
right matters so much. Hold that thought — it comes back in section 7.

### Rule 3: The pipe is squishy (the "tube law")

Arteries aren't metal. Push harder and they bulge a little:

> more pressure inside → pipe gets wider

The code uses a formula that says pressure depends on the *square root* of the
area, and that thin pipes are stiffer than fat ones (which is true of real
arteries).

Fun fact worth knowing: coronary arteries barely bulge at all — about **1.3%**
change in area over a whole heartbeat. They're pretty stiff. This turns out to
mean a detail we were worried about doesn't matter (see section 9).

---

## 4. The ends of the pipes (this is where the trouble is)

Rules 1–3 tell you what happens in the *middle* of a pipe. But you also have to
say what happens at the **ends**. These are called **boundary conditions**, and
they're where almost all the trouble lives.

### The top end (where blood enters)

The program just *tells* it the pressure: "at the opening, the pressure is this
wave, going up and down with each heartbeat." It reads this from a file or makes
up a realistic-looking wave.

**This is a good choice.** FFR divides by that pressure, so you want to control
it directly rather than simulate a whole heart to guess it.

### The splits (where one pipe becomes two)

At a Y-junction, the program enforces: blood in = blood out, and pressure
matches across the split. Sensible.

### The bottom ends (where blood leaves into the tiny vessels)

Past the arteries you can see on a scan, blood goes into millions of
microscopic vessels. You can't simulate those individually. So the program
replaces all of them with **three knobs**:

- a resistance (how hard it is to push through) — like a kinked hose
- a springiness (the vessels puff up and store a bit of blood) — like a balloon
- another resistance

This bundle has a name, a **Windkessel**, which is just German for "air chamber"
— the old fire-engine pumps used an air bubble to smooth out pumping. Same idea.

### The "make the heart work hard" trick

FFR is measured under stress, not at rest. Doctors inject a drug (adenosine)
that opens up all the tiny vessels so blood rushes through — that's when a bad
narrow spot reveals itself.

The program fakes this by just **turning the resistance knob down to 24%** of
normal. I checked: blood flow goes up 4.02×, which is right. Real hearts manage
about 4×. ✅

---

## 5. The clever shortcut at the narrow spot

Here's the thing: at a narrow spot, the 1D cheat **breaks**. Blood squirts
through the gap like a jet, swirls into a mess on the far side, and loses a
chunk of pressure in a way that "two numbers on a line" cannot describe.

So the program does something smart. At the narrow bit, it **stops simulating
and uses a formula instead**:

```
pressure lost  =  (rubbing)  +  (jet)  +  (getting the blood moving)
                   ↑ flow       ↑ flow²     ↑ small, cancels out over a beat
```

Three pieces:
1. **rubbing** — extra wall drag because the pipe got thin. Grows with flow.
2. **jet** — energy wasted squirting through and swirling. Grows with **flow squared.**
3. **getting it moving** — momentum, averages to zero over a full heartbeat.

And here's a genuinely nice piece of engineering in this code: it **pretends the
artery is healthy** in the simulation, then adds *only the extra* loss from the
formula. That way nothing gets counted twice. Easy thing to get wrong; this
code gets it right.

### ⚠️ Remember the `flow²`

I measured this. For the bad lesions in `examples/tree_9.json` (70–76% narrowed),
that middle **jet** term is **83–88% of all the pressure lost.**

So almost the entire answer rides on one term, and that term uses **flow
squared, not flow.** Keep reading — that's the bug.

---

## 6. 🐛 A real bug: nobody told the model the heart squeezes

> **Read this first.** When I wrote this section I called it *the* main problem. I was
> wrong, and I found out later. Two pieces of evidence corrected me:
>
> - A 2026 study tested this carefully and found the detailed flow wiggles barely change
>   the final FFR number.
> - The commercial system in the other paper in this folder **ignores this completely** —
>   no squeezing, no wiggles, just steady flow — and it gets the best accuracy in the field.
>
> So this is a **real** bug and worth fixing. It just isn't the *biggest* one. The biggest
> one is Section 7. Fix that first.
>
> Why the mistake happened: squeezing strongly affects how *uncertain* the answer is, but
> barely affects the answer *itself* — and I conflated those two things.

Here's what the program forgot.

The coronary arteries sit **on the heart muscle**. When your heart beats, the
muscle **clenches** — and squeezes those pipes shut from the outside.

So real coronary blood flow is **backwards from everything else in your body**:

- Everywhere else: heart squeezes → blood surges out. Flow peaks during the squeeze.
- **Coronary arteries: heart squeezes → pipes pinched → flow stalls.** Blood mostly
  flows **in between** beats, when the muscle relaxes.

Doctors call this "diastolic dominance." It is the single most distinctive thing
about coronary blood flow. **This code doesn't have it at all.** I searched the
whole codebase for any external squeezing pressure — there is none.

### What that actually does

I ran it and measured the flow over one heartbeat:

| | this model | real heart |
|---|---|---|
| when is flow highest? | **during** the squeeze | **between** squeezes |
| how bumpy is the flow? | almost flat (wobbles ±17%) | very bumpy (±50–70%) |

Peak flow comes out **22 milliseconds before** peak pressure — in the squeeze,
exactly backwards.

### Why "almost flat" is the expensive part

Go back to section 5. The big term uses **flow²**. And squaring does something
sneaky to bumpy numbers.

Take two sets of numbers that both **average 10**:

- Flat: `10, 10, 10, 10` → square them → average is **100**
- Bumpy: `2, 6, 14, 18` → square them → average is **145**

**Same average flow. 45% more squared-flow.** Squaring rewards the spikes.

So: the model has flat flow, real hearts have bumpy flow, the model's answer
depends on flow², and therefore **the model under-counts the pressure lost at
bad narrow spots.**

Under-counting lost pressure means FFR comes out **too high** — the model says
"this lesion is fine" when it isn't. That is the dangerous direction to be wrong in.

My estimate is it's worth up to about **0.1–0.2 of FFR** on severe lesions. That
estimate is a *worst case* — in reality, once more pressure is lost, less blood
flows, which loses less pressure, so it partly cancels itself. But the
**direction** is certain.

### One more thing that's just sad

The file `examples/inlet.csv` contains a complete, real-looking flow wave — the
whole shape, every wiggle. The code opens it, **averages it to a single number,
and throws the shape away** (`run_ffr.py`, lines 30–33).

The shape is exactly the information needed to fix this bug. It's already sitting
in the folder, unused.

---

## 7. 🏆 But here's the biggest problem of all

I tested every knob on a lesion that was right on the edge of the decision
(53% narrowed, FFR came out 0.8303 — the cutoff is 0.80).

Then I nudged one thing at a time and re-ran:

| what I changed | FFR became | changed the doctor's decision? |
|---|---|---|
| **measured the narrow spot 10% too thin** | 0.7652 | **YES — flipped to "operate"** |
| measured it 10% too wide | 0.8796 | no |
| guessed the drug response a bit wrong | 0.7853 | **YES — flipped** |
| guessed it wrong the other way | 0.8760 | no |
| used a different value for the jet constant | 0.7987 | **YES — flipped** |
| changed the flow-sharing rule | 0.8407 | no |
| **every single math/computer setting, combined** | **± 0.008** | **no** |

Look at that last row against the first one.

**The simulation math is the most reliable part of this entire program.** All the
computer-y settings together — grid spacing, time step, smoothing, junction
handling — move the answer by 0.008. Measuring the artery's width 10% wrong
moves it by **0.065**, which is **8 times worse** and flips the decision.

Why? Section 3, Rule 2. Pressure loss goes like **1/radius⁴**, and the jet term
squares the area ratio on top of that. **Small width mistakes get amplified
enormously.** A 10% error in a measurement becomes a 60% error in the answer.

### So the headline is:

> ## Don't rewrite the simulator. Measure the arteries better.

---

## 8. What to change, in order

*Order corrected since I first wrote this — see the note in Section 6. Width first.*

### 0️⃣ Write down what it does today, before changing anything

Run the three scripts in `tools/` and save the numbers. Once you start changing
physics you need to know what "before" looked like — and since the whole
simulator only moves the answer by 0.008, small changes are easy to misread as
real when they're just noise.

### 1️⃣ Measure artery width properly

Right now there's **no code at all** for turning a 3D shape into these pipe
numbers, and section 7 says that's the biggest error source — by a factor of
eight. So build it, and build it right:

❌ **Don't** measure width by "biggest ball that fits inside." Real lesions are
   lopsided (squashed on one side), and a ball only touches the narrow direction,
   so it reads too small — exactly where it hurts most.

✅ **Do** slice straight across the artery, measure the actual area of that slice,
   and work backwards: `width = √(area ÷ π)`.

### 2️⃣ Test it on real hearts

Download real coronary arteries from **vascularmodel.org** — free, real patients,
with reference answers included. Everything you've tested so far is artery shapes
*you generated yourself*, so you don't actually know how accurate this is yet.

### 3️⃣ Tell the model the heart squeezes

Add an outside-squeezing pressure that rises and falls with the heartbeat, and
feed it into the tube law. Roughly **30 lines of code**. A real, confirmed bug —
but it mostly changes how *confident* you can be in the answer, not the answer
itself, which is why it moved down from first place to third.

### 4️⃣ Stop using one magic number for all lesions

The "jet" constant is `1.52`. That value comes from an experiment in **1973**,
done on **smooth, round, rigid plastic tubes.** Real lesions are lumpy, lopsided,
and in squishy arteries.

And remember: that one constant drives 83–88% of the answer. The table in
section 7 shows changing it flips the decision.

The fix is to make it depend on the lesion's actual shape — how long it is, how
lopsided, how sharply it opens up — fitted against proper 3D simulations or lab
measurements. This is the best accuracy-per-effort job available, and it works
no matter which simulator you use.

### 5️⃣ *Then* make it fast

Only now is speed worth chasing — because step 4 needs thousands of runs to fit
those shapes. Each run currently takes about **50–80 seconds**. Rewriting it to
run on a graphics card (and to compute its own derivatives, so it can *fit*
parameters instead of you guessing them) pays off once you actually need
thousands of runs. **Not before.**

### 6️⃣ Last, the AI part

The original 2016 paper's whole point was: run the slow simulation thousands of
times on fake arteries, then train a neural network to imitate it instantly.
`coronary_tree_generator_v2.py` in this folder already makes those fake arteries.

**But do this last.** Never train a network to imitate a model you know is
biased — you'd just be teaching it the bug, permanently and much faster.

---

## 9. Things I checked that turned out FINE

Worth knowing so you don't waste time on them:

✅ **The squishy-pipe formula is slightly different from the paper's.** Different
   equation, same behavior for small stretches. Because coronary arteries only
   flex ~1.3%, the disagreement is about **0.14 mmHg** — nothing. Ignore it.

✅ **The hardest math in the file is correct.** There's a tricky term handling
   arteries that gradually taper. I checked the algebra by hand; it's exactly
   right. This is the thing most homemade versions of this code get wrong.

✅ **The "don't count it twice" bookkeeping works.** Genuinely well done.

✅ **The grid is fine.** Halving the spacing changes FFR by 0.008.

✅ **The flow-boost trick works.** Blood flow rises 4.02× under the fake drug,
   which matches real hearts.

✅ **`tests/validate.py` is good.** It checks against *exact pen-and-paper
   answers*, not just "same as last time." That's the right way. Keep it, and
   move it to `pytest` so you can run one test at a time.

---

## 10. The one-paragraph summary

This program takes a picture of heart arteries, squashes each artery into a line
carrying two numbers (width, flow), enforces three physics rules along it, bolts
simplified models onto the ends, and uses a formula at narrow spots where the
simplification breaks. **The physics engine is well built and the numbers it
produces are stable to ±0.008 — it is the most trustworthy part of the whole
program.**

The real problem isn't the simulator at all: **the answer is extremely sensitive
to how accurately you measure artery width, and that measuring code hasn't been
written yet.** A 10% width error moves the answer 8× more than every simulator
setting combined, and flips the doctor's decision. There's also a genuine bug —
the model forgot that a beating heart squeezes its own arteries — but that one
mostly widens the *uncertainty* rather than moving the answer, so it waits.

**Measure well. Then test on real hearts. Then fix the squeeze. Speed last.**

---

*`PLAN.md` is the current plan and the authoritative one.
`TECHNICAL_REPORT.md` has the equations, the measurements, and the sources —
note its recommendation ordering is superseded by `PLAN.md`.*
