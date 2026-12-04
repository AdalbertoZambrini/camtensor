//! A minimal, non-validating XML parser for SOAP responses.
//!
//! Builds a small element tree with namespace prefixes stripped (ONVIF
//! element names are unambiguous by local name). Handles the XML
//! declaration, comments, processing instructions, CDATA, character and
//! the predefined entity references. DTDs are rejected (no entity
//! expansion), and depth and size are bounded.

const MAX_DEPTH: usize = 64;
const MAX_LEN: usize = 8 << 20;

/// An element: local name, attributes (local names), text and children.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Element {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub text: String,
    pub children: Vec<Element>,
}

impl Element {
    /// First direct child named `name`.
    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.name == name)
    }

    /// Direct children named `name`.
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.name == name)
    }

    /// First descendant (depth first, including `self`) named `name`.
    pub fn find(&self, name: &str) -> Option<&Element> {
        if self.name == name {
            return Some(self);
        }
        self.children.iter().find_map(|c| c.find(name))
    }

    /// Follows a path of direct children.
    pub fn path(&self, names: &[&str]) -> Option<&Element> {
        names.iter().try_fold(self, |e, n| e.child(n))
    }

    /// Trimmed text of the child at `names`, if non-empty.
    pub fn text_at(&self, names: &[&str]) -> Option<String> {
        let t = self.path(names)?.text.trim();
        (!t.is_empty()).then(|| t.to_owned())
    }

    /// Attribute by local name.
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

fn local(name: &str) -> &str {
    name.rsplit_once(':').map_or(name, |(_, l)| l)
}

/// Escapes text for element content and attribute values.
pub(crate) fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

fn unescape(s: &str) -> Result<String, String> {
    if !s.contains('&') {
        return Ok(s.to_owned());
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let end = after.find(';').ok_or("unterminated entity")?;
        let ent = &after[..end];
        match ent {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ => {
                let code = if let Some(h) = ent.strip_prefix("#x").or(ent.strip_prefix("#X")) {
                    u32::from_str_radix(h, 16).ok()
                } else if let Some(d) = ent.strip_prefix('#') {
                    d.parse().ok()
                } else {
                    None
                };
                let c =
                    code.and_then(char::from_u32).ok_or_else(|| format!("bad entity &{ent};"))?;
                out.push(c);
            }
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Parses a document and returns its root element.
pub(crate) fn parse(doc: &str) -> Result<Element, String> {
    if doc.len() > MAX_LEN {
        return Err("XML document too large".into());
    }
    let doc = doc.strip_prefix('\u{feff}').unwrap_or(doc);
    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;
    let mut rest = doc;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            if let Some(top) = stack.last_mut() {
                top.text.push_str(&unescape(rest)?);
            } else if !rest.trim().is_empty() {
                return Err("text outside the root element".into());
            }
            break;
        };
        if lt > 0 {
            let text = &rest[..lt];
            if let Some(top) = stack.last_mut() {
                top.text.push_str(&unescape(text)?);
            } else if !text.trim().is_empty() {
                return Err("text outside the root element".into());
            }
        }
        rest = &rest[lt..];
        if let Some(r) = rest.strip_prefix("<?") {
            let end = r.find("?>").ok_or("unterminated processing instruction")?;
            rest = &r[end + 2..];
        } else if let Some(r) = rest.strip_prefix("<!--") {
            let end = r.find("-->").ok_or("unterminated comment")?;
            rest = &r[end + 3..];
        } else if let Some(r) = rest.strip_prefix("<![CDATA[") {
            let end = r.find("]]>").ok_or("unterminated CDATA")?;
            if let Some(top) = stack.last_mut() {
                top.text.push_str(&r[..end]);
            }
            rest = &r[end + 3..];
        } else if rest.starts_with("<!") {
            return Err("DTDs are not supported".into());
        } else if let Some(r) = rest.strip_prefix("</") {
            let end = r.find('>').ok_or("unterminated end tag")?;
            let name = local(r[..end].trim());
            let el = stack.pop().ok_or("unbalanced end tag")?;
            if el.name != name {
                return Err(format!("mismatched end tag </{name}> for <{}>", el.name));
            }
            match stack.last_mut() {
                Some(parent) => parent.children.push(el),
                None => root = Some(el),
            }
            rest = &r[end + 1..];
        } else {
            let (el, empty, consumed) = parse_start_tag(&rest[1..])?;
            rest = &rest[1 + consumed..];
            if root.is_some() {
                return Err("several root elements".into());
            }
            if empty {
                match stack.last_mut() {
                    Some(parent) => parent.children.push(el),
                    None => root = Some(el),
                }
            } else {
                if stack.len() >= MAX_DEPTH {
                    return Err("XML nesting too deep".into());
                }
                stack.push(el);
            }
        }
    }
    if !stack.is_empty() {
        return Err("unexpected end of document".into());
    }
    root.ok_or_else(|| "no root element".into())
}

/// Parses `name attr="v" ...>` or `.../>`; returns the element, whether it
/// is empty, and the number of bytes consumed (including `>`).
fn parse_start_tag(s: &str) -> Result<(Element, bool, usize), String> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'>' && b[i] != b'/' {
        i += 1;
    }
    let mut el = Element { name: local(&s[..i]).to_owned(), ..Default::default() };
    if el.name.is_empty() {
        return Err("empty tag name".into());
    }
    loop {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        match b.get(i) {
            None => return Err("unterminated start tag".into()),
            Some(b'>') => return Ok((el, false, i + 1)),
            Some(b'/') if b.get(i + 1) == Some(&b'>') => return Ok((el, true, i + 2)),
            _ => {}
        }
        let ks = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() && b[i] != b'>' {
            i += 1;
        }
        let key = s[ks..i].to_owned();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b.get(i) != Some(&b'=') {
            return Err(format!("attribute {key} without value"));
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let q = *b.get(i).ok_or("unterminated attribute")?;
        if q != b'"' && q != b'\'' {
            return Err(format!("unquoted attribute {key}"));
        }
        let vs = i + 1;
        let ve = vs + s[vs..].find(q as char).ok_or("unterminated attribute value")?;
        if !key.starts_with("xmlns") {
            el.attrs.push((local(&key).to_owned(), unescape(&s[vs..ve])?));
        }
        i = ve + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soap_document() {
        let doc = r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- comment -->
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope" xmlns:tt="x">
 <SOAP-ENV:Body>
  <trt:GetProfilesResponse>
   <trt:Profiles token="prof&amp;1" fixed='true'><tt:Name>Main &lt;HD&gt; &#233;&#x41;</tt:Name></trt:Profiles>
   <trt:Profiles token="p2"><tt:Name><![CDATA[Sub <SD>]]></tt:Name><tt:Empty/></trt:Profiles>
  </trt:GetProfilesResponse>
 </SOAP-ENV:Body>
</SOAP-ENV:Envelope>"#;
        let root = parse(doc).unwrap();
        assert_eq!(root.name, "Envelope");
        let resp = root.find("GetProfilesResponse").unwrap();
        let profiles: Vec<_> = resp.children_named("Profiles").collect();
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].attr("token"), Some("prof&1"));
        assert_eq!(profiles[0].text_at(&["Name"]).as_deref(), Some("Main <HD> éA"));
        assert_eq!(profiles[1].text_at(&["Name"]).as_deref(), Some("Sub <SD>"));
        assert!(profiles[1].child("Empty").is_some());
        assert_eq!(escape("a<b>&\"'"), "a&lt;b&gt;&amp;&quot;&apos;");
    }

    #[test]
    fn rejects_bad_documents() {
        for bad in [
            "",
            "<a>",
            "<a></b>",
            "<a/><b/>",
            "<!DOCTYPE x [<!ENTITY e 'x'>]><a>&e;</a>",
            "<a x=1/>",
            "<a>&bogus;</a>",
            "text<a/>",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let deep = "<a>".repeat(100) + &"</a>".repeat(100);
        assert!(parse(&deep).is_err());
    }

    #[test]
    fn malformed_input_does_not_panic() {
        let doc = r#"<?xml version="1.0"?><s:E xmlns:s="x" a='1' b="&lt;é&#x41;"><s:B><![CDATA[x]]><!-- c --><t:N k="v"/>é&amp;</s:B></s:E>"#;
        assert!(parse(doc).is_ok());
        // Every prefix and every single-character deletion.
        let chars: Vec<char> = doc.chars().collect();
        for n in 0..chars.len() {
            let _ = parse(&chars[..n].iter().collect::<String>());
            let mut c = chars.clone();
            c.remove(n);
            let _ = parse(&c.iter().collect::<String>());
        }
        for bad in [
            "<",
            "</",
            "<a",
            "<a b",
            "<a b=",
            "<a b='",
            "<a b='x'",
            "<a/",
            "<a>&",
            "<a>&#;</a>",
            "<a>&#x110000;</a>",
            "<a>&#99999999999999999999;</a>",
            "<é b='x'/><",
            "<a>]]></a>",
            "<![CDATA[",
            "<!--",
            "<?",
            "<a></a></a>",
        ] {
            let _ = parse(bad);
        }
        // Pseudo-random documents from XML-ish tokens.
        let tokens = [
            "<",
            ">",
            "/",
            "a",
            "s:b",
            "=",
            "\"",
            "'",
            "&",
            ";",
            "#x",
            "amp",
            "<!--",
            "-->",
            "<![CDATA[",
            "]]>",
            "<?",
            "?>",
            " ",
            "é",
            "<!",
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let mut d = String::new();
            for _ in 0..(x % 40) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                d.push_str(tokens[(x % tokens.len() as u64) as usize]);
            }
            let _ = parse(&d);
        }
    }
}
