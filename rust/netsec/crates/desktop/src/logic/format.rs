//! Number formatting shared by every page (port of `presentation.tsx` `percent` and `number`).

/// `0.12345` → `"12.35%"`; anything missing or non-finite → `"Unavailable"`.
pub fn percent(value:Option<f64>)->String{
    match value{Some(v) if v.is_finite()=>format!("{:.2}%",v*100.0),_=>"Unavailable".into()}
}

/// `toLocaleString('en-US',{maximumFractionDigits:precision})`: thousands separators, at most `precision`
/// fraction digits, trailing zeros dropped; missing or non-finite → `"Unavailable"`.
pub fn number(value:Option<f64>,precision:usize)->String{
    let Some(v)=value.filter(|v|v.is_finite()) else{return "Unavailable".into()};
    let fixed=format!("{:.*}",precision,v.abs());
    let (whole,fraction)=fixed.split_once('.').map_or((fixed.as_str(),""),|(w,f)|(w,f));
    let fraction=fraction.trim_end_matches('0');
    let mut grouped=String::new();
    for (i,c) in whole.chars().enumerate(){
        if i>0&&(whole.len()-i)%3==0{grouped.push(',');}
        grouped.push(c);
    }
    let negative=v<0.0&&(whole.chars().any(|c|c!='0')||!fraction.is_empty());
    format!("{}{grouped}{}{fraction}",if negative{"-"}else{""},if fraction.is_empty(){""}else{"."})
}

/// `number` with the default precision of 4.
pub fn num(value:Option<f64>)->String{number(value,4)}

/// Reads a JSON number as `f64`.
pub fn f(value:&serde_json::Value)->Option<f64>{value.as_f64()}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn percent_matches_presentation(){
        assert_eq!(percent(Some(0.123456)),"12.35%");
        assert_eq!(percent(Some(1.0)),"100.00%");
        assert_eq!(percent(None),"Unavailable");
        assert_eq!(percent(Some(f64::NAN)),"Unavailable");
    }
    #[test]fn number_matches_en_us_locale(){
        assert_eq!(number(Some(1234567.891),4),"1,234,567.891");
        assert_eq!(number(Some(0.000012345),6),"0.000012");
        assert_eq!(number(Some(-0.25),4),"-0.25");
        assert_eq!(number(Some(-0.00001),4),"0");
        assert_eq!(number(Some(42.0),4),"42");
        assert_eq!(number(Some(999.99999),4),"1,000");
        assert_eq!(number(None,4),"Unavailable");
        assert_eq!(num(Some(f64::INFINITY)),"Unavailable");
    }
}
