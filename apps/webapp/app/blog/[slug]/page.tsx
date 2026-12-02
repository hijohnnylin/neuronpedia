import { getBlogDateString, getPostBySlug, PostMetaData } from '@/app/blog/blog-util';
import BlogNewsletterSignup from '@/app/home/blog-newsletter-signup';
import BreadcrumbsComponent from '@/components/breadcrumbs-component';
import { BreadcrumbLink } from '@/components/shadcn/breadcrumbs';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { ASSET_BASE_URL } from '@/lib/env';
import { Metadata } from 'next';
import Image from 'next/image';
import { notFound } from 'next/navigation';
import BlogSidebar from '../blog-sidebar';

type Props = {
  params: Promise<{
    slug: string;
  }>;
};

const getPageData = async (slug: string): Promise<{ meta: PostMetaData; content: any }> => {
  const post = await getPostBySlug(slug);
  if (!post) {
    notFound();
  }
  return { meta: post.meta, content: post.content };
};

export async function generateMetadata(props: Props): Promise<Metadata> {
  const params = await props.params;
  const { meta } = await getPageData(params.slug);
  // Give one image only. With more, X and other sites can show the blog image instead of the post image.
  const previewImage = meta.imagePreview || `${ASSET_BASE_URL}/blog/the-residual-stream.jpg`;
  return {
    title: { absolute: `${meta.title} | The Residual Stream` },
    description: meta.description,
    twitter: {
      card: 'summary_large_image',
      title: `${meta.title} | The Residual Stream`,
      description: meta.description,
      images: [{ url: previewImage }],
    },
    openGraph: {
      title: `${meta.title} | The Residual Stream`,
      description: meta.description,
      url: `/blog/${params.slug}`,
      images: [{ url: previewImage }],
      locale: 'en_US',
      type: 'website',
      siteName: 'Neuronpedia',
    },
  };
}

export default async function Page(props: Props) {
  const params = await props.params;
  const { meta, content } = await getPageData(params.slug);
  return (
    <div className="flex w-full flex-col items-center justify-start">
      <BreadcrumbsComponent
        crumbsArray={[
          <BreadcrumbLink href="/blog" key={1}>
            Residual Stream - Blog
          </BreadcrumbLink>,
          <BreadcrumbLink href={`/blog/${params.slug}`} key={2}>
            {/* @ts-ignore */}
            {meta.title}
          </BreadcrumbLink>,
        ]}
      />
      <div className="-mb-4 mt-4 flex w-full max-w-screen-sm justify-center px-2 sm:px-0">
        <BlogNewsletterSignup />
      </div>
      <div className="flex w-full max-w-screen-lg flex-col items-center justify-start px-2 pt-4 text-slate-800 sm:flex-row sm:items-start sm:justify-center sm:gap-x-7 sm:px-0">
        <div className="sm:sticky sm:left-0 sm:top-[100px]">
          <BlogSidebar />
        </div>

        <Card className="mb-12 mt-2 w-full bg-white">
          <CardHeader className="flex flex-col px-3 pb-1 sm:px-8">
            <Image
              src={meta.image}
              alt={meta.title}
              width={800}
              height={400}
              className="w-full rounded-md border border-slate-100"
            />
            <CardTitle className="pb-0 pt-5 text-[22px] font-bold leading-snug text-slate-800 sm:text-[28px]">
              {meta.title}
            </CardTitle>
            <div className="mb-2 text-[15px] font-medium text-slate-800">{meta.description}</div>
            <div className="font-sans text-[12px] font-medium text-slate-400">
              By {meta.author} · {getBlogDateString(meta.date)}
            </div>
          </CardHeader>
          <CardContent className="w-full px-3 pb-6 pt-0 sm:px-8">
            <div className="prose font-sans text-slate-700">{content}</div>
            <div className="flex w-full flex-row items-center justify-between gap-x-2 pt-16">
              <a href="/blog" className="text-[14px] font-medium text-sky-700 hover:underline">
                ← Back to Blog
              </a>
              <a href="/" className="text-[14px] font-medium text-sky-700 hover:underline">
                Home
              </a>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
