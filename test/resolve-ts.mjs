// Lets `node --test` run the TypeScript sources directly: they import siblings as "./x.js"
// (as pi's loader expects), so map a relative .js import to the .ts file beside it.
import { existsSync } from "node:fs";
import { registerHooks } from "node:module";
import { fileURLToPath } from "node:url";

registerHooks({
    resolve(specifier, context, nextResolve) {
        if (specifier.startsWith(".") && specifier.endsWith(".js") && context.parentURL?.startsWith("file:")) {
            const ts = new URL(specifier.replace(/\.js$/, ".ts"), context.parentURL);
            if (existsSync(fileURLToPath(ts))) return nextResolve(ts.href, context);
        }
        return nextResolve(specifier, context);
    },
});
