// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
	site: 'https://warpra.liceron.in',
	redirects: { '/docs': '/docs/getting-started/' },
	integrations: [
		starlight({
			title: 'Warpra',
			description: 'Stateful agent graphs in Rust: every step saved, pause for a person, rewind and serve over HTTP.',
			favicon: '/favicon.svg',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/Liceron/warpra' }],
			customCss: [
				'@fontsource-variable/geist',
				'@fontsource-variable/geist-mono',
				'@fontsource-variable/bricolage-grotesque',
				'./src/styles/theme.css',
			],
			components: {
				Footer: './src/components/Footer.astro',
				SiteTitle: './src/components/SiteTitle.astro',
				ThemeProvider: './src/components/ThemeProvider.astro',
			},
			expressiveCode: {
				themes: ['github-dark', 'github-light'],
				defaultProps: { frame: 'code' },
				styleOverrides: {
					borderRadius: '10px',
					borderColor: 'var(--sl-color-hairline)',
					codeFontFamily: "'Geist Mono Variable', ui-monospace, monospace",
					codeFontSize: '0.84rem',
					frames: { shadowColor: 'transparent' },
				},
			},
			sidebar: [
				{
					label: 'Start',
					items: [
						{ label: 'Getting started', slug: 'docs/getting-started' },
						{ label: 'Concepts at a glance', slug: 'docs/concepts-at-a-glance' },
					],
				},
				{
					label: 'Concepts',
					items: [
						{ label: 'State and channels', slug: 'docs/concepts/state-and-channels' },
						{ label: 'Nodes, edges and routing', slug: 'docs/concepts/nodes-edges-routing' },
						{ label: 'Interrupts and human-in-the-loop', slug: 'docs/concepts/interrupts' },
						{ label: 'Checkpoints and time travel', slug: 'docs/concepts/checkpoints' },
						{ label: 'Streaming', slug: 'docs/concepts/streaming' },
						{ label: 'Functional API', slug: 'docs/concepts/functional-api' },
						{ label: 'Runtime, durability, timeouts', slug: 'docs/concepts/runtime' },
					],
				},
				{
					label: 'Prebuilt',
					items: [
						{ label: 'ReAct agent', slug: 'docs/prebuilt/react-agent' },
						{ label: 'ToolNode', slug: 'docs/prebuilt/tool-node' },
						{ label: 'Conditions', slug: 'docs/prebuilt/conditions' },
					],
				},
				{
					label: 'Server',
					items: [
						{ label: 'Warpra server', slug: 'docs/server/overview' },
						{ label: 'Python and JavaScript clients', slug: 'docs/server/clients' },
						{ label: 'Configuration', slug: 'docs/server/configuration' },
						{ label: 'Deployment', slug: 'docs/server/deployment' },
					],
				},
				{
					label: 'Project',
					items: [
						{ label: 'Status and roadmap', slug: 'docs/project/status' },
						{ label: 'License and credits', slug: 'docs/project/license' },
					],
				},
			],
		}),
	],
});
