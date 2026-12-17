# C-THRU: ISRO LISS-IV & Sentinel-1 Cloud Removal
Cloud removal for ISRO LISS-IV optical imagery fused with Sentinel-1 SAR.

## Web Application (Streamlit)

To install dependencies and run the Streamlit web application:

```bash
pip install streamlit
streamlit run app.py
```

## Payment Processing & Commercial Billing Architecture

The application currently operates in **DEMO Mode** (`demo_mode = true` in `site_config.toml`). All plan switches (e.g. Free to Pro) are simulated: no real financial transactions take place, and credit/debit card numbers are never accepted, collected, or stored.

To transition from demo mode to real production payment collection, the following prerequisites and technical infrastructure must be implemented:

1. **Merchant Legal & Tax Setup**:
   - Registered business entity and merchant account.
   - Tax registration numbers (e.g., GSTIN in India, VAT/sales tax registration in relevant operating jurisdictions) with automated tax calculation on invoices.

2. **PCI-DSS Compliance & Tokenization**:
   - Zero-cardholder-data footprint on application servers: all credit/debit card entries must be tokenized directly through vetted provider elements (such as Stripe Elements or Razorpay Checkout). The application database must never see, log, or store Primary Account Numbers (PANs) or CVVs.

3. **Payment Provider Integration**:
   - Payment provider test mode sandbox keys (e.g. Stripe `pk_test_...` / `sk_test_...` or Razorpay test keys).
   - Server-side cryptographic webhook signature verification (e.g., verifying `Stripe-Signature` header via webhook secrets) to securely handle asynchronous events such as `checkout.session.completed`, `invoice.payment_failed`, and `customer.subscription.deleted`.

4. **Legal Terms & Regulatory Agreements**:
   - Legally vetted Terms of Service covering service level agreements (SLAs), API fair-use quotas, and liability disclaimers for cloud-clearing geospatial analytics.
   - Comprehensive Privacy Policy detailing data controller identity, data retention timelines (ephemeral vs saved GeoTIFFs), user rights under GDPR / DPDP Act, and international data transfer disclosures.
   - Refund and subscription cancellation policy compliant with statutory consumer rights.
