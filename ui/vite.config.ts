import { renameSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig, type Plugin } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

const outDir = fileURLToPath(new URL('../src/agent_eval_workbench/_web_assets', import.meta.url))

function renameTemplate(): Plugin {
  return {
    name: 'agenteval-rename-template',
    closeBundle() {
      const source = new URL('index.html', `file://${outDir}/`)
      const target = new URL('report_template.html', `file://${outDir}/`)
      renameSync(fileURLToPath(source), fileURLToPath(target))
    },
  }
}

export default defineConfig({
  plugins: [vue(), viteSingleFile(), renameTemplate()],
  build: {
    outDir,
    emptyOutDir: true,
    target: 'es2020',
    cssCodeSplit: false,
    cssMinify: false,
    assetsInlineLimit: 100000000,
  },
})
