# RiverRat in the browser

The [model card](https://phyous.github.io/river-rat-poker/) and [playground](https://phyous.github.io/river-rat-poker/play.html) are static files in [public](public/). The site runs directly from this folder. A GitHub Pages workflow publishes it from the main branch.

## Run locally

From this directory, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory public` and visit [the local site](http://127.0.0.1:8000/). You need a modern browser with WebAssembly SIMD and gzip decompression. No account or game server is required.

Opening the playground seats you across from RiverRat. Each player starts with 20,000 chips and the blinds start at 50 and 100. Chips carry over between hands until one player has them all. An option in the table menu deals 20,000 fresh chips every hand instead. The next hand deals itself. **Round analysis** replays the last hand from your seat in a second copy of the engine and shows which play would have earned more. RiverRat starts calculating during the deal. Your hands and scores stay on your device. The table menu also offers tournament and practice games for two to six players.

The [manifest](public/engine/manifest.json) selects RiverRat for heads-up play. It downloads about 23 MB of compressed WebAssembly and network weights. GitHub Pages runs the single-threaded build. Common opening decisions are precomputed for 20,000-chip stacks. At other stack sizes the same networks and solver play without the tables and habits learned for that depth. The browser uses the same learned weights with a smaller search budget for other openings, flops and turns. Its decisions can differ from benchmark play. The [opening example test](test_specialist.mjs) uses the same files as the playground.

## Check the site

With Node.js, npm, Google Chrome and the local server running, run these commands from this directory.

```sh
npm ci
npm test
node test_release.mjs
node test_guide.mjs
node test_play.mjs
node test_analysis.mjs
node test_versions.mjs
node test_specialist.mjs
node test_table.mjs
node test_speed.mjs 1
```

To test a deployment, pass its root URL to `test_release.mjs` and its full `play.html` URL to `test_guide.mjs`, `test_play.mjs`, `test_analysis.mjs`, `test_versions.mjs` and `test_table.mjs`. For a WebKit check, install Playwright’s WebKit browser and append `--webkit` after the URL for `test_table.mjs` or `test_analysis.mjs`.

The speed check runs the packaged WebAssembly directly. Use `0` for the touch setting and `1` for the desktop setting. It times preparation and response separately, then checks that preparing a move leaves the probabilities and values unchanged.

## Credits

The site serves [Newsreader](public/notices/newsreader.txt) and [DM Sans](public/notices/dm-sans.txt) locally. See the [Rust library notices](public/notices/rust.html) for the compiled engine and [artwork notes](ARTWORK.md) for the illustration.
