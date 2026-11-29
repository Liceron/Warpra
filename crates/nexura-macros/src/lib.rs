//! Procedural macros for Nexura.
//!
//! # `#[tool]`
//!
//! Turns an `async fn` into a [`nexura_core::Tool`] implementation. The function's doc comment
//! becomes the tool description, `/// * name - text` style lines or `#[doc]` on parameters are not
//! required: parameter docs are taken from an `# Arguments` section of the form
//! `* `param` - description` when present.
//!
//! ```ignore
//! use nexura_macros::tool;
//!
//! /// Look up order delivery status.
//! ///
//! /// # Arguments
//! /// * `order_id` - The order identifier.
//! #[tool(requires_approval = false, effect = "pure")]
//! async fn lookup_order(order_id: String) -> nexura_core::Result<serde_json::Value> {
//!     Ok(serde_json::json!({"order_id": order_id, "status": "Out for Delivery"}))
//! }
//!
//! let t = lookup_order(); // a struct implementing nexura_core::Tool
//! ```
//!
//! Supported parameter types map to JSON Schema: `String`/`&str`-like → string, integer types →
//! integer, `f32`/`f64` → number, `bool` → boolean, `Vec<T>` → array, `Option<T>` → optional `T`,
//! `serde_json::Value` → any, and any other type → `{"type":"object"}` deserialized with serde.
//! A parameter named `ctx` of type `&ToolContext` / `ToolContext` receives the call context and is
//! not part of the schema. The return type must be `Result<T>` where `T: serde::Serialize`;
//! strings are returned verbatim, other values as JSON.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Expr, ExprLit, FnArg, GenericArgument, ItemFn, Lit, Meta, Pat, PathArguments, Token, Type,
};

struct ToolArgs {
    name: Option<String>,
    description: Option<String>,
    requires_approval: bool,
    effect: Option<String>,
}

impl Parse for ToolArgs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut out = ToolArgs { name: None, description: None, requires_approval: false, effect: None };
        let metas = Punctuated::<Meta, Token![,]>::parse_terminated(input)?;
        for m in metas {
            match &m {
                Meta::NameValue(nv) => {
                    let key = nv.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
                    match (&key[..], &nv.value) {
                        ("name", Expr::Lit(ExprLit { lit: Lit::Str(s), .. })) => out.name = Some(s.value()),
                        ("description", Expr::Lit(ExprLit { lit: Lit::Str(s), .. })) => {
                            out.description = Some(s.value())
                        }
                        ("effect", Expr::Lit(ExprLit { lit: Lit::Str(s), .. })) => {
                            let v = s.value();
                            if !["pure", "idempotent", "non_idempotent", "reconcilable"].contains(&v.as_str()) {
                                return Err(syn::Error::new_spanned(
                                    &nv.value,
                                    "effect must be one of pure, idempotent, non_idempotent, reconcilable",
                                ));
                            }
                            out.effect = Some(v)
                        }
                        ("requires_approval", Expr::Lit(ExprLit { lit: Lit::Bool(b), .. })) => {
                            out.requires_approval = b.value
                        }
                        _ => return Err(syn::Error::new_spanned(&m, "unknown or invalid #[tool] argument")),
                    }
                }
                Meta::Path(p) if p.is_ident("requires_approval") => out.requires_approval = true,
                _ => return Err(syn::Error::new_spanned(&m, "unknown #[tool] argument")),
            }
        }
        Ok(out)
    }
}

fn doc_lines(attrs: &[syn::Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(ExprLit { lit: Lit::Str(s), .. }) => Some(s.value().trim().to_string()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// Split docs into (description, param docs).
fn parse_docs(lines: &[String]) -> (String, Vec<(String, String)>) {
    let mut desc = Vec::new();
    let mut params = Vec::new();
    let mut in_args = false;
    for l in lines {
        if l.starts_with('#') {
            in_args = l.trim_start_matches('#').trim().eq_ignore_ascii_case("arguments");
            continue;
        }
        if in_args {
            let t = l.trim_start_matches(['*', '-']).trim();
            if let Some((name, text)) = t.split_once(" - ").or_else(|| t.split_once(": ")) {
                params.push((name.trim().trim_matches('`').to_string(), text.trim().to_string()));
            }
        } else {
            desc.push(l.clone());
        }
    }
    let joined = desc.join("\n");
    (joined.trim().to_string(), params)
}

fn last_segment(ty: &Type) -> Option<(String, Option<&Type>)> {
    if let Type::Path(tp) = ty {
        let seg = tp.path.segments.last()?;
        let inner = match &seg.arguments {
            PathArguments::AngleBracketed(ab) => ab.args.iter().find_map(|a| match a {
                GenericArgument::Type(t) => Some(t),
                _ => None,
            }),
            _ => None,
        };
        return Some((seg.ident.to_string(), inner));
    }
    None
}

fn is_option(ty: &Type) -> bool {
    matches!(last_segment(ty), Some((n, Some(_))) if n == "Option")
}

fn is_ctx(ty: &Type) -> bool {
    let t = match ty {
        Type::Reference(r) => &*r.elem,
        other => other,
    };
    matches!(last_segment(t), Some((n, _)) if n == "ToolContext")
}

fn schema_for(ty: &Type) -> TokenStream2 {
    let Some((name, inner)) = last_segment(ty) else {
        return quote!(::serde_json::json!({}));
    };
    match name.as_str() {
        "String" | "str" | "char" => quote!(::serde_json::json!({"type": "string"})),
        "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" => {
            quote!(::serde_json::json!({"type": "integer"}))
        }
        "f32" | "f64" => quote!(::serde_json::json!({"type": "number"})),
        "bool" => quote!(::serde_json::json!({"type": "boolean"})),
        "Value" => quote!(::serde_json::json!({})),
        "Vec" | "HashSet" | "BTreeSet" => {
            let items = inner.map(schema_for).unwrap_or_else(|| quote!(::serde_json::json!({})));
            quote!(::serde_json::json!({"type": "array", "items": #items}))
        }
        "Option" => inner.map(schema_for).unwrap_or_else(|| quote!(::serde_json::json!({}))),
        "HashMap" | "BTreeMap" | "Map" => quote!(::serde_json::json!({"type": "object"})),
        _ => quote!(::serde_json::json!({"type": "object"})),
    }
}

/// Define a tool from an async function. See the crate docs.
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = syn::parse_macro_input!(attr as ToolArgs);
    let func = syn::parse_macro_input!(item as ItemFn);
    match expand(args, func) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn expand(args: ToolArgs, func: ItemFn) -> syn::Result<TokenStream2> {
    if func.sig.asyncness.is_none() {
        return Err(syn::Error::new_spanned(&func.sig, "#[tool] functions must be async"));
    }
    let vis = &func.vis;
    let fn_name = &func.sig.ident;
    let tool_name = args.name.clone().unwrap_or_else(|| fn_name.to_string());
    let (doc_desc, param_docs) = parse_docs(&doc_lines(&func.attrs));
    let description = args.description.clone().unwrap_or(doc_desc);
    let impl_fn = format_ident!("__nexura_tool_impl_{}", fn_name);
    let struct_name = format_ident!("__NexuraTool_{}", fn_name);

    let mut props = Vec::new();
    let mut required = Vec::new();
    let mut extract = Vec::new();
    let mut call_args = Vec::new();

    for input in &func.sig.inputs {
        let FnArg::Typed(pt) = input else {
            return Err(syn::Error::new_spanned(input, "#[tool] functions cannot take self"));
        };
        let Pat::Ident(pi) = &*pt.pat else {
            return Err(syn::Error::new_spanned(&pt.pat, "#[tool] parameters must be simple identifiers"));
        };
        let ident = &pi.ident;
        let ty = &*pt.ty;
        if is_ctx(ty) {
            if matches!(ty, Type::Reference(_)) {
                call_args.push(quote!(ctx));
            } else {
                call_args.push(quote!(ctx.clone()));
            }
            continue;
        }
        let pname = ident.to_string();
        let schema = schema_for(ty);
        let pdoc = param_docs.iter().find(|(n, _)| *n == pname).map(|(_, d)| d.clone());
        let with_doc = match pdoc {
            Some(d) => quote!({ let mut s = #schema; if let Some(o) = s.as_object_mut() { o.insert("description".into(), ::serde_json::Value::String(#d.to_string())); } s }),
            None => schema,
        };
        props.push(quote!(props.insert(#pname.to_string(), #with_doc);));
        let optional = is_option(ty);
        if !optional {
            required.push(pname.clone());
        }
        let missing = if optional {
            quote!(::serde_json::Value::Null)
        } else {
            quote!(return Err(::nexura_core::NexuraError::ToolValidation { tool: #tool_name.to_string(), message: format!("missing required argument '{}'", #pname) }))
        };
        extract.push(quote! {
            let #ident: #ty = {
                let raw = match obj.get(#pname) { Some(v) => v.clone(), None => { #missing } };
                ::serde_json::from_value(raw).map_err(|e| ::nexura_core::NexuraError::ToolValidation {
                    tool: #tool_name.to_string(),
                    message: format!("argument '{}': {}", #pname, e),
                })?
            };
        });
        call_args.push(quote!(#ident));
    }

    let effect = match args.effect.as_deref() {
        Some("pure") => quote!(::nexura_core::ToolEffect::Pure),
        Some("idempotent") => quote!(::nexura_core::ToolEffect::Idempotent),
        Some("reconcilable") => quote!(::nexura_core::ToolEffect::Reconcilable),
        _ => quote!(::nexura_core::ToolEffect::NonIdempotent),
    };
    let requires_approval = args.requires_approval;

    let mut impl_sig = func.sig.clone();
    impl_sig.ident = impl_fn.clone();
    let block = &func.block;
    let attrs: Vec<_> = func.attrs.iter().filter(|a| !a.path().is_ident("doc")).collect();

    Ok(quote! {
        #(#attrs)*
        #[doc(hidden)]
        #[allow(non_snake_case, clippy::too_many_arguments)]
        #impl_sig #block

        #[doc(hidden)]
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Default)]
        #vis struct #struct_name;

        #[::async_trait::async_trait]
        impl ::nexura_core::Tool for #struct_name {
            fn spec(&self) -> ::nexura_core::ToolSpec {
                let mut props = ::serde_json::Map::new();
                #(#props)*
                let required: Vec<&str> = vec![#(#required),*];
                ::nexura_core::ToolSpec::new(
                    #tool_name,
                    #description,
                    ::serde_json::json!({
                        "type": "object",
                        "properties": ::serde_json::Value::Object(props),
                        "required": required,
                        "additionalProperties": false,
                    }),
                )
            }
            fn name(&self) -> String { #tool_name.to_string() }
            fn requires_approval(&self) -> bool { #requires_approval }
            fn effect(&self) -> ::nexura_core::ToolEffect { #effect }
            async fn call(
                &self,
                arguments: ::serde_json::Value,
                ctx: &::nexura_core::ToolContext,
            ) -> ::nexura_core::Result<::nexura_core::ToolOutput> {
                let _ = ctx;
                let empty = ::serde_json::Map::new();
                let obj = match &arguments {
                    ::serde_json::Value::Object(o) => o,
                    ::serde_json::Value::Null => &empty,
                    _ => return Err(::nexura_core::NexuraError::ToolValidation {
                        tool: #tool_name.to_string(),
                        message: "arguments must be a JSON object".to_string(),
                    }),
                };
                #(#extract)*
                let out = #impl_fn(#(#call_args),*).await?;
                let v = ::serde_json::to_value(&out)?;
                Ok(::nexura_core::ToolOutput::json(v))
            }
        }

        #[doc = #description]
        #vis fn #fn_name() -> #struct_name { #struct_name }
    })
}
