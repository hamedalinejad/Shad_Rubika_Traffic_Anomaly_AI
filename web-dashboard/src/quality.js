import {fetchJson} from './api/client';
(()=>{
 const host=document.createElement("div");
 document.body.append(host);
 const root=host.attachShadow({mode:"open"});
 root.innerHTML=`<style>
 *{box-sizing:border-box;font:14px Tahoma,Arial,sans-serif}
 button,select{cursor:pointer;border:1px solid #7292ac;border-radius:9px;padding:8px 13px;background:#123456;color:white}
 #open{position:fixed;bottom:12px;left:12px;z-index:10000}
 dialog{background:#101f30;color:#ecf5ff;border:1px solid #516d83;border-radius:16px;padding:22px;width:min(900px,96vw)}
 dialog::backdrop{background:#020915aa}header{display:flex;align-items:center;gap:12px;flex-wrap:wrap}strong{font-weight:bold;font-size:18px;flex:1}
 section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:12px 8px;text-align:right;border-bottom:1px solid #304456}th,p{color:#a8c4db;line-height:1.9}td:first-child{color:#60dec6}p{font-size:12px}
 </style><button id="open">وضعیت مدل‌ها</button><dialog dir="rtl"><header><strong>کیفیت پیش‌بینی شبکه</strong><select aria-label="افق پیش‌بینی"></select><button id="close">بستن</button></header>
 <p>آمادگی نشان می‌دهد برای هر ده افق چه سهمی از ۷۲۰ نمونه لازم برای ارزیابی جمع شده است. این جدول باند ۸۰٪ هر افق را می‌سنجد. پوشش باند رخداد و مقایسهٔ زمان‌های مشترک در زیر نمودار هر سیگنال قرار دارد.</p>
 <section><table><thead><tr>${['مدل','سیگنال','وضعیت','آخرین مبدأ','آمادگی','نمونه','پوشش ۸۰٪','خطای مطلق','عرض باند ۸۰٪'].map(v=>'<th>'+v+'</th>').join('')}</tr></thead><tbody></tbody></table></section><p id="note"></p></dialog>`;
 const el=q=>root.querySelector(q), dialog=el('dialog'), select=el('select');
 for(let i=1;i<=10;i++)select.add(new Option(i*2+" دقیقه",i-1));
 const fmt=x=>x==null?'—':x.toLocaleString('fa-IR',{maximumFractionDigits:2});
 let request=0;
 async function refresh(){
  if(!dialog.open)return;
  const id=++request;
  try{
   const rows=await fetchJson('/api/ai/quality');
   if(id!==request)return;
   el('tbody').replaceChildren();
   for(const row of rows){
    const h=row.horizons?.[select.value]||{}, tr=el('tbody').insertRow();
    for(const value of [row.model,row.signal,row.error?'خطای مدل':row.stale?'قدیمی':row.training?'آموزش':row.origin?'فعال':'منتظر داده',row.origin?new Date(row.origin).toLocaleString('fa-IR',{timeZone:'Asia/Tehran'}):'—',row.maturity==null?'—':fmt(row.maturity)+'٪',fmt(h.n),h.n?fmt(100*h.coverage80)+'٪':'—',fmt(h.mae),fmt(h.width)])tr.insertCell().textContent=value;
   }
   el('#note').textContent='آخرین دریافت '+new Date().toLocaleTimeString('fa-IR');
  }catch{if(id!==request)return;el('#note').textContent='ارتباط با سرویس ارزیابی برقرار نشد. داده‌های قبلی ممکن است قدیمی باشند.'}
 }
 el('#open').onclick=()=>{dialog.showModal();refresh()};
 el('#close').onclick=()=>dialog.close();
 select.onchange=refresh;setInterval(refresh,30000);
})();
