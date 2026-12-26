# Model card and playground

The [model card](https://phyous.github.io/river-rat-poker/) and [playground](https://phyous.github.io/river-rat-poker/play.html) are static files in [public](public/). The site runs directly from this folder. A GitHub Pages workflow publishes it from the main branch.

## Run locally

From this directory, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory public` and visit [the local site](http://127.0.0.1:8000/). You need a modern browser with WebAssembly SIMD and gzip decompression. No account or game server is required.

Select **Play a hand** to start Population. Choose **Playground** for the full menu. Balanced supports two to six players. Specialist can take a minute per decision on a single thread. Saved hands and scores stay in this browser under the site's origin. Slumbot is an external link to a separate site.

The [manifest](public/engine/manifest.json) lists the compiled engines and network weights. The default for tournaments is G4. The [Population build instructions](../engine/population/README.md) explain how to update both WebAssembly variants. Standard GitHub Pages runs the single-threaded variant.

## Check the site

With Node.js, npm, Google Chrome and the local server running, run these commands from this directory.

```sh
npm ci
npm test
node test_release.mjs
node test_guide.mjs
node test_play.mjs
node test_specialist.mjs
```

To test a deployment, pass its root URL to `test_release.mjs` and its full `play.html` URL to `test_guide.mjs` and `test_play.mjs`.

## Credits

The site serves [Newsreader](public/notices/newsreader.txt) and [DM Sans](public/notices/dm-sans.txt) locally. See the [Rust library notices](public/notices/rust.html) for the compiled engine and [artwork notes](ARTWORK.md) for the illustration.
